#include <taskflow/core/error.hpp>          // must precede the notifiers
#include <taskflow/core/atomic_notifier.hpp>
#include <taskflow/core/nonblocking_notifier.hpp>
#include <atomic>
#include <thread>
#include <vector>
#include <chrono>
#include <cstdio>
#include <cstdlib>

// Report a detected bug by calling fail(). Returning 0 means "no bug found".
[[noreturn]] inline void fail(const char* why) {
  std::fprintf(stderr, "DETECTED: %s\n", why);
  std::exit(1);
}

#include <memory>
#include <algorithm>
#include <cstdint>

// ---------------------------------------------------------------------------
// Lost-wakeup litmus test for tf::NonblockingNotifier.
//
// The two-phase protocol is a store-buffer (Dekker) pattern:
//
//    waiter  : RMW(state += prewait) ; FENCE ; load(predicate)
//    notifier: store(predicate)      ; FENCE ; load(state)
//
// Only if *both* fences are sequentially consistent is it impossible for the
// waiter to miss the predicate while the notifier misses the waiter.  The
// window in which the two must collide is a few nanoseconds wide, so the test
// is built as a litmus test:
//
//   * a driver thread and its waiter(s) re-synchronize for every attempt and
//     the driver then publishes the predicate + notifies after a randomized
//     sub-100ns offset, so the notification keeps landing inside the
//     prepare_wait() -> predicate-recheck window;
//   * most groups use a *single* waiter: the attempt is only a few hundred ns
//     long and there is no CAS contention on the notifier state that could
//     accidentally rescue a waiter that the notifier failed to observe;
//   * exactly ONE notify call per attempt (a second one would repair a lost
//     wakeup and hide the bug);
//   * several groups run in parallel, each with its own notifier.
//
// A correct implementation must always complete every attempt; a stall of
// several seconds therefore means a waiter is parked although the predicate
// was published before the notification -> lost wakeup.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

std::atomic<bool>        g_stop{false};
std::atomic<const char*> g_fail{nullptr};

// very short, randomized delay used to scan the critical window
inline void tiny_spin(unsigned n) {
  volatile unsigned sink = 0;
  for (unsigned i = 0; i < n; ++i) {
    sink = sink + 1u;
  }
}

// a worker thread detected the bug: hand the message to main (which owns
// stderr/exit) and, if main does not terminate us, terminate ourselves.
[[noreturn]] void report_and_die(const char* why) {
  const char* expect = nullptr;
  g_fail.compare_exchange_strong(expect, why);
  for (int i = 0; i < 200; ++i) {               // at most 2s of grace
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  fail(why);
}

struct Group {
  tf::NonblockingNotifier notifier;
  const unsigned W;
  alignas(64) std::atomic<uint64_t> gen{0};       // attempt published by driver
  alignas(64) std::atomic<uint64_t> data{0};      // the wait predicate
  alignas(64) std::atomic<unsigned> arrived{0};
  alignas(64) std::atomic<unsigned> finished{0};
  alignas(64) std::atomic<uint64_t> attempts{0};
  explicit Group(unsigned w) : notifier(w), W(w) {}
};

// --------------------------------------------------------------------------
// waiter: textbook two-phase wait, as documented by the notifier itself
// --------------------------------------------------------------------------
void waiter_fn(Group* G, size_t id) {
  for (uint64_t g = 1; ; ++g) {
    unsigned spins = 0;
    for (;;) {
      if (G->gen.load(std::memory_order_acquire) >= g) {
        break;
      }
      if (g_stop.load(std::memory_order_relaxed)) {
        return;
      }
      if (++spins >= 20000u) {
        spins = 0;
        std::this_thread::yield();
      }
    }

    G->arrived.fetch_add(1, std::memory_order_acq_rel);

    if (G->data.load(std::memory_order_relaxed) < g) {   // predicate false
      G->notifier.prepare_wait(id);
      if (G->data.load(std::memory_order_relaxed) >= g) { // re-check
        G->notifier.cancel_wait(id);
      }
      else {
        G->notifier.commit_wait(id);
      }
    }

    G->finished.fetch_add(1, std::memory_order_acq_rel);
  }
}

// --------------------------------------------------------------------------
// driver: publish the predicate and issue exactly one notification, aimed at
// the prepare_wait()/re-check window of its waiter(s)
// --------------------------------------------------------------------------
void driver_fn(Group* G, uint64_t seed) {

  uint64_t rng = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
  auto nextr = [&]() {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
  };

  const unsigned W = G->W;

  for (uint64_t g = 1; ; ++g) {

    if (g_stop.load(std::memory_order_relaxed)) {
      return;
    }

    G->arrived.store(0, std::memory_order_relaxed);
    G->finished.store(0, std::memory_order_relaxed);
    G->gen.store(g, std::memory_order_release);

    const uint64_t r = nextr();

    if ((r & 7u) != 7u) {
      // tight sync: wait until every waiter is just about to enter the
      // two-phase protocol, then offset by a randomized handful of cycles
      auto t0 = clk::now();
      unsigned spins = 0;
      while (G->arrived.load(std::memory_order_acquire) != W) {
        if (++spins >= 20000u) {
          spins = 0;
          if (clk::now() - t0 > std::chrono::seconds(5)) {
            report_and_die("deadlock: waiters never reached the two-phase "
                           "wait protocol");
          }
          std::this_thread::yield();
        }
      }
      tiny_spin(static_cast<unsigned>((r >> 3) & 127u));
    }
    else {
      // occasionally run ahead of the waiters: the notification is issued
      // before (or while) they call prepare_wait()
      tiny_spin(static_cast<unsigned>((r >> 3) & 1023u));
    }

    // ---- publish predicate, then exactly one notification ----------------
    G->data.store(g, std::memory_order_relaxed);
    const unsigned which = static_cast<unsigned>((r >> 20) & 3u);
    if (W == 1 && which == 0) {
      G->notifier.notify_one();
    }
    else if (W == 1 && which == 1) {
      G->notifier.notify_n(1);
    }
    else {
      G->notifier.notify_all();
    }

    // ---- every waiter must come back -------------------------------------
    {
      auto t0 = clk::now();
      unsigned spins = 0;
      while (G->finished.load(std::memory_order_acquire) != W) {
        if (++spins >= 20000u) {
          spins = 0;
          if (clk::now() - t0 > std::chrono::seconds(5)) {
            std::fprintf(stderr,
              "stalled group: waiters=%u returned=%u committed=%zu "
              "attempts=%llu\n",
              W, G->finished.load(std::memory_order_relaxed),
              G->notifier.num_waiters(),
              static_cast<unsigned long long>(
                G->attempts.load(std::memory_order_relaxed)));
            report_and_die("lost wakeup: a waiter is still parked although "
                           "the predicate was published before the "
                           "notification");
          }
          std::this_thread::yield();
        }
      }
    }

    if (G->notifier.num_waiters() != 0) {
      report_and_die("notifier still reports committed waiters after every "
                     "waiter returned from the wait protocol");
    }

    G->attempts.fetch_add(1, std::memory_order_relaxed);
  }
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) {
    hc = 4;
  }
  unsigned budget = std::min(hc, 32u);
  if (budget < 2) {
    budget = 2;
  }

  // one group with 3 waiters (covers prewait stack / multi-waiter paths),
  // the rest are fast 1-waiter litmus groups
  std::vector<unsigned> ws;
  if (budget >= 6) {
    ws.push_back(3);
    budget -= 4;
  }
  while (budget >= 2 && ws.size() < 8) {
    ws.push_back(1);
    budget -= 2;
  }
  if (ws.empty()) {
    ws.push_back(1);
  }

  std::vector<std::unique_ptr<Group>> groups;
  groups.reserve(ws.size());
  for (unsigned w : ws) {
    groups.emplace_back(new Group(w));
  }

  std::vector<std::thread> threads;
  for (size_t i = 0; i < groups.size(); ++i) {
    Group* G = groups[i].get();
    for (unsigned k = 0; k < G->W; ++k) {
      threads.emplace_back(waiter_fn, G, static_cast<size_t>(k));
    }
    threads.emplace_back(driver_fn, G, static_cast<uint64_t>(i + 1));
  }

  // a "round" is a 4ms stress window; failures are reported by the worker
  // threads and picked up here at round granularity
  const auto t_begin  = clk::now();
  const auto deadline = t_begin + std::chrono::seconds(11);

  uint64_t round = 1;
  for (; round <= 100000; ++round) {
    if (const char* why = g_fail.load(std::memory_order_acquire)) {
      fail(why);
    }
    if (clk::now() >= deadline) {
      break;
    }
    std::fprintf(stderr, "ROUND %llu\n", static_cast<unsigned long long>(round));
    std::this_thread::sleep_for(std::chrono::milliseconds(4));
  }

  if (const char* why = g_fail.load(std::memory_order_acquire)) {
    fail(why);
  }

  g_stop.store(true, std::memory_order_release);
  for (auto& t : threads) {
    t.join();
  }

  if (const char* why = g_fail.load(std::memory_order_acquire)) {
    fail(why);
  }

  uint64_t total = 0;
  for (auto& G : groups) {
    total += G->attempts.load(std::memory_order_relaxed);
    if (G->notifier.num_waiters() != 0) {
      fail("waiters remain committed in the notifier at shutdown");
    }
  }

  std::fprintf(stderr,
    "completed %llu rounds, %llu wait/notify races over %zu groups, "
    "no bug found\n",
    static_cast<unsigned long long>(round - 1),
    static_cast<unsigned long long>(total), groups.size());

  return 0;
}

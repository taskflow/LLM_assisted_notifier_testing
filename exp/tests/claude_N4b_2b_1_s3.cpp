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

// ---------------------------------------------------------------------------
// Lost-wakeup stress test for tf::NonblockingNotifier
//
// Structure of one round:
//
//   1. All N worker threads are released from a gate; each of them performs
//        prepare_wait(wid);  (predicate is always false here)  commit_wait(wid);
//      so every thread ends up *parked* (committed waiter state).
//
//   2. The main thread spins on notifier.num_waiters() until it equals N.
//      This guarantees that every single thread has completed the two-phase
//      protocol and is genuinely parked (state == kWaiting) before *any*
//      notification is issued.  A lost wakeup therefore cannot be masked by a
//      racing pre-waiter that simply cancels or spins.
//
//   3. The main thread then wakes the parked threads in randomly sized
//      batches, using notify_one() / notify_n() / notify_all(), and checks
//      that *exactly* the expected number of threads wake up:
//        - fewer  -> detected by a timeout  (lost wakeup / deadlock)
//        - more   -> detected by the counter and a short grace period
//      It also cross-checks num_waiters() against the number of waiters that
//      should still be parked.
//
// Every blocking wait in the main thread is bounded by a timeout, so a lost
// wakeup shows up as a reported failure rather than as a hang.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>

namespace {

using Clock = std::chrono::steady_clock;

constexpr int  kMaxRounds   = 20000;                       // hard bound
const auto     kTimeBudget  = std::chrono::seconds(15);    // wall-clock bound
const auto     kOpTimeout   = std::chrono::seconds(4);     // deadlock detector

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
  uint64_t next() {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
  }
  uint32_t bounded(uint32_t n) { return n ? static_cast<uint32_t>(next() % n) : 0u; }
};

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  const size_t N = std::min<size_t>(8, std::max<size_t>(4, hw));

  tf::NonblockingNotifier notifier(N);

  if (notifier.size() != N) {
    fail("notifier.size() does not match the requested number of waiters");
  }

  std::atomic<uint64_t> gate{0};       // round gate for the workers
  std::atomic<bool>     stop{false};
  std::atomic<int>      woken{0};      // threads that returned from commit_wait

  auto worker = [&](size_t wid, uint64_t seed) {
    Rng rng(seed);
    volatile unsigned sink = 0;
    uint64_t my = 1;                   // gate value this thread waits for
    for (;;) {
      uint64_t cur = gate.load(std::memory_order_acquire);
      while (cur < my) {
        gate.wait(cur, std::memory_order_acquire);
        cur = gate.load(std::memory_order_acquire);
      }
      if (stop.load(std::memory_order_acquire)) {
        break;
      }

      // jitter so that the order in which waiters push themselves onto the
      // internal stack varies from round to round
      unsigned spin = rng.bounded(512);
      for (unsigned i = 0; i < spin; ++i) { sink = sink + 1; }
      if (spin & 1u) { std::this_thread::yield(); }

      // two-phase wait; the predicate is *always* false in this test, so the
      // thread must always become a committed waiter and must only return
      // when it is explicitly notified.
      notifier.prepare_wait(wid);
      notifier.commit_wait(wid);

      woken.fetch_add(1, std::memory_order_seq_cst);
      ++my;
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(N);
  for (size_t i = 0; i < N; ++i) {
    threads.emplace_back(worker, i, 0x1234567ull * (i + 1) + 7);
  }

  Rng rng(0xC0FFEEull);
  const auto t0 = Clock::now();

  for (int round = 1; round <= kMaxRounds; ++round) {

    if (Clock::now() - t0 > kTimeBudget) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    woken.store(0, std::memory_order_seq_cst);

    // release all workers for this round
    gate.fetch_add(1, std::memory_order_seq_cst);
    gate.notify_all();

    // ---- 1. force *all* threads into the committed waiter state ------------
    {
      auto deadline = Clock::now() + kOpTimeout;
      while (notifier.num_waiters() != N) {
        if (Clock::now() > deadline) {
          fail("timeout while waiting for all threads to become committed waiters");
        }
        std::this_thread::yield();
      }
    }

    if (woken.load(std::memory_order_seq_cst) != 0) {
      fail("a thread returned from commit_wait before any notification was issued");
    }

    // ---- 2. wake them in batches and count exactly ------------------------
    size_t remaining = N;
    int    expected  = 0;

    while (remaining > 0) {

      size_t k    = 1 + rng.bounded(static_cast<uint32_t>(remaining));
      int    mode = static_cast<int>(rng.bounded(3));

      if (mode == 2) {
        k = remaining;              // notify_all() releases every parked waiter
      }
      expected += static_cast<int>(k);

      switch (mode) {
        case 0:
          for (size_t i = 0; i < k; ++i) notifier.notify_one();
          break;
        case 1:
          notifier.notify_n(k);
          break;
        default:
          notifier.notify_all();
          break;
      }

      // ---- 3. exactly `expected` threads must have woken up ---------------
      auto deadline = Clock::now() + kOpTimeout;
      for (;;) {
        int w = woken.load(std::memory_order_seq_cst);
        if (w == expected) break;
        if (w > expected) {
          fail("more threads woke up than were notified");
        }
        if (Clock::now() > deadline) {
          fail("lost wakeup: notified waiters never woke up (deadlock detected)");
        }
        std::this_thread::yield();
      }

      // short grace period to catch surplus wakeups
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      if (woken.load(std::memory_order_seq_cst) != expected) {
        fail("surplus wakeup: a waiter woke up without being notified");
      }

      remaining -= k;

      if (notifier.num_waiters() != remaining) {
        fail("num_waiters() does not match the number of still-parked waiters");
      }
    }

    if (woken.load(std::memory_order_seq_cst) != static_cast<int>(N)) {
      fail("round finished with an incorrect total number of wakeups");
    }
    if (notifier.num_waiters() != 0) {
      fail("waiters remain committed after all of them were notified");
    }
  }

  // ---- shutdown -----------------------------------------------------------
  stop.store(true, std::memory_order_seq_cst);
  gate.fetch_add(1, std::memory_order_seq_cst);
  gate.notify_all();

  for (auto& t : threads) {
    t.join();
  }

  if (notifier.num_waiters() != 0) {
    fail("waiters still parked at shutdown");
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

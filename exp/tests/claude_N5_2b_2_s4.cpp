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
// ---------------------------------------------------------------------------

#include <memory>
#include <algorithm>
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

// one notifier + one waiter thread + one notifier thread
struct alignas(64) Pair {
  tf::NonblockingNotifier* nf {nullptr};   // leaked on purpose (see below)
  int mode {0};                            // 0: notify-spam, 1: producer/consumer
  alignas(64) std::atomic<int> work {0};
  alignas(64) std::atomic<int> stop {0};
  alignas(64) std::atomic<int> finished {0};
  alignas(64) std::atomic<unsigned long long> commits {0};
  alignas(64) std::atomic<unsigned long long> notifies {0};
};

std::atomic<int> g_round_stop {0};

// short, non-optimizable busy delay (~1-2 ns per iteration)
inline void spin(unsigned n) {
  volatile unsigned s = 0;
  for(unsigned i = 0; i < n; ++i) {
    s = s + i;
  }
}

inline uint64_t xs(uint64_t& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17;
  return s;
}

// The waiter follows the documented two-phase protocol exactly.
// predicate := (stop != 0) || (work != 0)
void waiter_fn(Pair* p) {
  tf::NonblockingNotifier* nf = p->nf;
  for(;;) {
    if(p->stop.load(std::memory_order_acquire)) {
      break;
    }
    if(p->work.load(std::memory_order_acquire) != 0) {
      p->work.store(0, std::memory_order_release);   // consume
      continue;
    }
    nf->prepare_wait(0);
    if(p->stop.load(std::memory_order_acquire) ||
       p->work.load(std::memory_order_acquire) != 0) {
      nf->cancel_wait(0);
      continue;
    }
    p->commits.fetch_add(1, std::memory_order_relaxed);
    nf->commit_wait(0);          // push onto stack, then park  <-- race window
  }
  p->finished.store(1, std::memory_order_release);
}

void notifier_fn(Pair* p, uint64_t seed, clk::time_point deadline) {
  tf::NonblockingNotifier* nf = p->nf;
  uint64_t s  = (seed << 1) | 1u;
  uint64_t it = 0;

  while(!g_round_stop.load(std::memory_order_relaxed)) {

    if((++it & 0x3F) == 0 && clk::now() >= deadline) {
      break;
    }

    if(p->mode == 0) {
      // ---- notify-spam mode -------------------------------------------------
      // The waiter parks as fast as it can; we sweep the notification phase
      // over the push->park window with a randomized sub-microsecond delay.
      spin(static_cast<unsigned>(xs(s) & 0x3FFu));      // 0 .. ~1 us
      if((xs(s) & 0xFu) == 0) {
        nf->notify_all();
      }
      else {
        nf->notify_one();
      }
      p->notifies.fetch_add(1, std::memory_order_relaxed);
    }
    else {
      // ---- producer/consumer mode ------------------------------------------
      if(p->work.load(std::memory_order_acquire) == 0) {
        // let the consumer travel from "consumed" towards commit_wait()
        spin(static_cast<unsigned>(xs(s) & 0x1FFu));
        p->work.store(1, std::memory_order_release);    // predicate first ...
        // ... then aim the notification at the push->park window
        spin(static_cast<unsigned>(xs(s) & 0x3Fu));
        if((xs(s) & 0xFu) == 0) {
          nf->notify_all();
        }
        else {
          nf->notify_one();
        }
        p->notifies.fetch_add(1, std::memory_order_relaxed);
      }
      else {
        std::this_thread::yield();
      }
    }
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) {
    hw = 4;
  }
  const size_t P = std::max<size_t>(4, std::min<size_t>(24, hw));  // pairs

  const auto t_begin        = clk::now();
  const auto start_deadline = t_begin + std::chrono::milliseconds(16000);
  const auto round_len      = std::chrono::milliseconds(120);

  unsigned long long total_commits  = 0;
  unsigned long long total_notifies = 0;

  for(int round = 1; round <= 1000000; ++round) {

    if(clk::now() >= start_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    g_round_stop.store(0, std::memory_order_relaxed);

    // ---- build the pairs ---------------------------------------------------
    std::vector<std::unique_ptr<Pair>> pairs;
    pairs.reserve(P);
    for(size_t i = 0; i < P; ++i) {
      auto p  = std::make_unique<Pair>();
      // one waiter slot per notifier => notify_one() takes the stack path
      p->nf   = new tf::NonblockingNotifier(1);   // intentionally leaked
      p->mode = static_cast<int>(i & 1u);         // half spam, half producer
      pairs.push_back(std::move(p));
    }

    const auto rdl = clk::now() + round_len;

    std::vector<std::thread> waiters, notifiers;
    waiters.reserve(P);
    notifiers.reserve(P);
    for(size_t i = 0; i < P; ++i) {
      waiters.emplace_back(waiter_fn, pairs[i].get());
    }
    for(size_t i = 0; i < P; ++i) {
      notifiers.emplace_back(notifier_fn, pairs[i].get(),
        static_cast<uint64_t>(round) * 1315423911ull +
        static_cast<uint64_t>(i)     * 2654435761ull + 12345ull, rdl);
    }

    std::this_thread::sleep_for(round_len);
    g_round_stop.store(1, std::memory_order_relaxed);
    for(auto& t : notifiers) {
      t.join();
    }

    // ---- shutdown handshake: predicate first, then notify repeatedly ------
    for(auto& p : pairs) {
      p->stop.store(1, std::memory_order_release);
    }

    const auto give_up = clk::now() + std::chrono::milliseconds(6000);
    size_t remaining = 0;
    for(;;) {
      remaining = 0;
      for(auto& p : pairs) {
        if(!p->finished.load(std::memory_order_acquire)) {
          ++remaining;
          p->nf->notify_all();   // a correct notifier must release the waiter
        }
      }
      if(remaining == 0 || clk::now() >= give_up) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    if(remaining != 0) {
      for(size_t i = 0; i < P; ++i) {
        Pair* p = pairs[i].get();
        if(!p->finished.load(std::memory_order_acquire)) {
          std::fprintf(stderr,
            "  stuck pair %zu: mode=%d work=%d parked(kWaiting)=%zu "
            "commit_waits=%llu notifies=%llu\n",
            i, p->mode, p->work.load(std::memory_order_relaxed),
            p->nf->num_waiters(),
            p->commits.load(std::memory_order_relaxed),
            p->notifies.load(std::memory_order_relaxed));
        }
      }
      std::fflush(stderr);
      // Do not join / destroy anything: the lost waiter is parked forever.
      fail("lost wakeup: waiter stayed parked after the predicate was set and "
           "notify_all() was called repeatedly for 6s");
    }

    for(auto& t : waiters) {
      t.join();
    }

    for(auto& p : pairs) {
      total_commits  += p->commits.load(std::memory_order_relaxed);
      total_notifies += p->notifies.load(std::memory_order_relaxed);
    }
    // notifiers are leaked on purpose (never destructed)
  }

  std::fprintf(stderr,
    "no bug found (pairs=%zu commit_waits=%llu notifies=%llu)\n",
    P, total_commits, total_notifies);
  return 0;
}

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
// Test: notification interleaved into the prepare_wait -> commit_wait window.
//
// Protocol per round (fully ordered, no reliance on luck):
//
//   waiter i                              notifier
//   --------------------------------      --------------------------------
//   prepare_wait(i)                       wait until nready == K
//   p = predicate            (false)      predicate = 1
//   nready++                              notify_*()   <-- inside the window
//   wait for go                           go = 1
//   commit_wait(i)
//
// The notification therefore always happens strictly after every waiter has
// re-checked the predicate and strictly before any waiter calls commit_wait,
// and it always resolves *all* outstanding pre-wait tickets.  With the
// documented epoch/ticket semantics every commit_wait must observe
// (state_epoch - my_epoch) > 0 and return immediately: no thread may park,
// and no thread may block.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

volatile unsigned g_sink = 0u;

void burn(unsigned n) {
  unsigned x = g_sink;
  for(unsigned i = 0; i < n; ++i) {
    x = x * 1664525u + 1013904223u;
  }
  g_sink = x;
}

} // namespace

int main() {

  const auto  t0         = clk::now();
  const auto  budget     = std::chrono::seconds(14);
  const int   MAX_ROUNDS = 3000;
  const size_t NSLOTS    = 8;   // notifier capacity (>= K, so notify_n uses its loop)

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    if(clk::now() - t0 > budget) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    const int    mode  = round % 8;
    const size_t K     = (mode < 3) ? size_t(1) : ((mode == 7) ? size_t(2) : size_t(4));
    const bool   extra = (((round >> 3) & 1) != 0);

    tf::NonblockingNotifier notifier(NSLOTS);

    std::atomic<int> predicate{0};
    std::atomic<int> nready{0};
    std::atomic<int> go{0};
    std::atomic<int> ndone{0};

    std::vector<std::thread> threads;
    threads.reserve(K + 2);

    // ---------------- waiters ----------------
    for(size_t i = 0; i < K; ++i) {
      threads.emplace_back([&, i]{

        burn((unsigned)(((unsigned)round * 131u + (unsigned)i * 17u) % 64u) * 8u);

        // user-side fast path check (predicate cannot be set yet)
        if(predicate.load(std::memory_order_acquire) != 0) {
          // Not reachable under this protocol; still must keep the handshake
          // alive so that the round cannot dead-lock the test itself.
          nready.fetch_add(1, std::memory_order_release);
          while(go.load(std::memory_order_acquire) == 0) {
            std::this_thread::yield();
          }
          ndone.fetch_add(1, std::memory_order_release);
          return;
        }

        notifier.prepare_wait(i);

        // re-check inside the two-phase protocol
        const bool p = (predicate.load(std::memory_order_acquire) != 0);

        // publish "I am a pre-waiter that already re-checked the predicate"
        nready.fetch_add(1, std::memory_order_release);

        // let the notifier fire inside the prepare_wait/commit_wait window
        while(go.load(std::memory_order_acquire) == 0) {
          std::this_thread::yield();
        }

        if(p) {
          notifier.cancel_wait(i);
        }
        else {
          notifier.commit_wait(i);   // must return at once (already notified)
        }

        if(predicate.load(std::memory_order_acquire) == 0) {
          fail("waiter resumed while the predicate was still false "
               "(impossible under the test protocol - state/epoch handling broken)");
        }

        ndone.fetch_add(1, std::memory_order_release);
      });
    }

    // ---------------- notifier ----------------
    threads.emplace_back([&]{
      while(nready.load(std::memory_order_acquire) < (int)K) {
        std::this_thread::yield();
      }

      predicate.store(1, std::memory_order_release);

      switch(mode) {
        case 0:  notifier.notify_one();      break;                 // K == 1
        case 1:  notifier.notify_all();      break;                 // K == 1
        case 2:  notifier.notify_n(1);       break;                 // K == 1
        case 3:  notifier.notify_all();      break;                 // K == 4
        case 4:  notifier.notify_n(K);       break;                 // K == 4 < NSLOTS
        case 5:  for(size_t k = 0; k < K; ++k) notifier.notify_one();
                 break;                                             // K == 4
        case 6:  notifier.notify_n(NSLOTS);  break;                 // -> notify_all
        default: notifier.notify_n(K);                              // K == 2
                 notifier.notify_one();                             // surplus notify
                 break;
      }

      go.store(1, std::memory_order_release);
      ndone.fetch_add(1, std::memory_order_release);
    });

    // ---------------- optional second notifier (extra interleaving) --------
    if(extra) {
      threads.emplace_back([&]{
        burn((unsigned)(((unsigned)round * 977u) % 251u) * 16u);
        notifier.notify_one();  // can only ever hit a pre-waiter or the empty case
        ndone.fetch_add(1, std::memory_order_release);
      });
    }

    // ---------------- observe the round ----------------
    const int  expected = (int)K + 1 + (extra ? 1 : 0);
    const auto deadline = clk::now() + std::chrono::milliseconds(2000);

    while(ndone.load(std::memory_order_acquire) < expected) {

      // Every pre-wait ticket was resolved before any commit_wait was entered,
      // hence no thread may ever become a parked (committed) waiter.
      if(notifier.num_waiters() != 0) {
        fail("a thread parked inside commit_wait although it had been notified "
             "between prepare_wait and commit_wait (lost wake-up)");
      }

      if(clk::now() > deadline) {
        if(notifier.num_waiters() != 0) {
          fail("thread parked and never woken after a notification issued "
               "between prepare_wait and commit_wait (lost wake-up)");
        }
        fail("timeout: a thread did not return (blocked in commit_wait / "
             "cancel_wait / notify_*) after a notification interleaved between "
             "prepare_wait and commit_wait");
      }

      std::this_thread::yield();
    }

    for(auto& t : threads) {
      t.join();
    }

    if(notifier.num_waiters() != 0) {
      fail("a committed waiter is still registered after all waiters returned");
    }

    // ---------------- state-consistency probe ----------------
    // If the round leaked a pre-waiter ticket or desynchronised the epoch, this
    // prepare_wait/cancel_wait pair can never complete.
    {
      std::atomic<int> probe_done{0};
      std::thread probe([&]{
        notifier.prepare_wait(0);
        notifier.cancel_wait(0);
        notifier.notify_one();     // must hit the "no waiters" fast path
        probe_done.store(1, std::memory_order_release);
      });

      const auto pdl = clk::now() + std::chrono::milliseconds(1500);
      while(probe_done.load(std::memory_order_acquire) == 0) {
        if(clk::now() > pdl) {
          fail("notifier state corrupted after the round: prepare_wait/cancel_wait "
               "could not complete (leaked pre-waiter count or epoch mismatch)");
        }
        std::this_thread::yield();
      }
      probe.join();

      if(notifier.num_waiters() != 0) {
        fail("notifier reports committed waiters after the state-consistency probe");
      }
    }

    // notifier destructor asserts that pre-wait count / waiter stack are clean
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

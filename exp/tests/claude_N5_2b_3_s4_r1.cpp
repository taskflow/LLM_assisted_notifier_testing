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

#include <algorithm>

// ---------------------------------------------------------------------------
// Target race (lost wake-up in the park/unpark handshake)
//
//   waiter (commit_wait)                      notifier (notify_* -> _unpark)
//   ---------------------------------------   --------------------------------
//   w->state = kNotSignaled
//   CAS: push w onto the waiter stack
//                              <== HERE ==>   pop w, exchange(w->state,kSignaled)
//                                             (sees kNotSignaled -> no futex wake)
//   _park(): store kWaiting  (clobbers it!)
//            wait(kWaiting)  -> blocks forever
//
// The victim has already been removed from the stack, so no later notification
// can reach it: the thread is lost permanently.  The window is a couple of ns,
// so the test maximises (1) the number of push/park events, (2) the promptness
// of the matching unpark, and (3) the involuntary-preemption rate (threads that
// repeatedly sleep for a few microseconds generate a steady stream of timer
// interrupts / wake-up preemptions that can freeze a waiter inside the window).
//
// Detection: at the end of every round the predicate `stop` is set and
// notify_all() is pumped until every thread returned.  With a correct notifier
// each parked waiter is still on the stack and must be woken; a thread that
// stays blocked proves the wake-up was lost.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

volatile unsigned g_sink = 0u;

inline unsigned lcg(unsigned& s) {
  s = s * 1664525u + 1013904223u;
  return s;
}

inline void tiny_pause(unsigned n) {
#if defined(__x86_64__) || defined(__i386__)
  for(unsigned i = 0; i < n; ++i) { __builtin_ia32_pause(); }
#else
  unsigned x = g_sink;
  for(unsigned i = 0; i < n; ++i) { x = x * 7u + 1u; }
  g_sink = x;
#endif
}

} // namespace

int main() {

  const auto t0            = clk::now();
  const auto spawn_budget  = std::chrono::milliseconds(15000);  // stop opening rounds
  const auto drain_budget  = std::chrono::milliseconds(3000);   // per-round shutdown

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) { hc = 4u; }

  for(int round = 1; round <= 100000; ++round) {

    if(clk::now() - t0 > spawn_budget) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    // ---- configuration (alternate mild / heavy oversubscription) ----------
    unsigned Wu = ((round % 3) == 0) ? (4u * hc) : (2u * hc);
    if(Wu < 8u)  { Wu = 8u;  }
    if(Wu > 96u) { Wu = 96u; }
    const size_t W = Wu;                       // waiter threads == notifier slots

    unsigned NNu = hc / 2u;
    if(NNu < 1u) { NNu = 1u; }
    if(NNu > 3u) { NNu = 3u; }
    const size_t NN = NNu;                     // notifying threads
    const size_t J  = 4;                       // preemption/jitter threads
    const size_t M  = 1;                       // cache-line stealing monitor

    tf::NonblockingNotifier notifier(W);

    std::atomic<int>       stop{0};            // the wait predicate
    std::atomic<long long> pending{0};         // "someone is about to park"
    std::atomic<int>       ndone{0};
    std::atomic<unsigned long long> commits{0};

    std::vector<std::thread> ths;
    ths.reserve(W + NN + J + M);

    // ------------------------- waiters ------------------------------------
    for(size_t i = 0; i < W; ++i) {
      ths.emplace_back([&, i]{
        unsigned s = (unsigned)(i * 2654435761u) ^ (unsigned)(round * 40503) ^ 0x9e3779b9u;
        unsigned long long n = 0;

        while(stop.load(std::memory_order_acquire) == 0) {

          notifier.prepare_wait(i);

          // re-check the predicate inside the two-phase protocol
          if(stop.load(std::memory_order_acquire) != 0) {
            notifier.cancel_wait(i);
            break;
          }

          // occasionally exercise the cancel path as well
          if((lcg(s) >> 28) == 0u) {
            notifier.cancel_wait(i);
            continue;
          }

          // announce the imminent park so a notifier can fire right on top of
          // the stack-push / park handshake
          pending.fetch_add(1, std::memory_order_release);

          notifier.commit_wait(i);   // may park; must never be lost
          ++n;
        }

        commits.fetch_add(n, std::memory_order_relaxed);
        ndone.fetch_add(1, std::memory_order_release);
      });
    }

    // ------------------------- notifiers ----------------------------------
    for(size_t k = 0; k < NN; ++k) {
      ths.emplace_back([&, k]{
        unsigned s = (unsigned)(k * 97u + (unsigned)round * 7919u + 12345u);
        unsigned idle = 0;

        while(stop.load(std::memory_order_relaxed) == 0) {

          long long p = 0;
          if(pending.load(std::memory_order_acquire) > 0) {
            p = pending.exchange(0, std::memory_order_acq_rel);
          }

          if(p > 0) {
            idle = 0;
            const unsigned r = lcg(s) >> 29;
            if(r == 0u) {
              notifier.notify_all();
            }
            else if(p == 1) {
              notifier.notify_one();
            }
            else {
              notifier.notify_n((size_t)p);
            }
          }
          else if(++idle >= 512u) {
            // flush waiters that parked without a matching outstanding ticket
            idle = 0;
            notifier.notify_all();
          }

          tiny_pause(4);
        }

        ndone.fetch_add(1, std::memory_order_release);
      });
    }

    // ------------- jitter threads (raise the preemption rate) --------------
    for(size_t k = 0; k < J; ++k) {
      ths.emplace_back([&, k]{
        unsigned s = (unsigned)(k * 7717u + (unsigned)round * 131u + 7u);
        while(stop.load(std::memory_order_relaxed) == 0) {
          std::this_thread::sleep_for(std::chrono::microseconds(5 + (lcg(s) % 45u)));
        }
        ndone.fetch_add(1, std::memory_order_release);
      });
    }

    // ---- monitor: keeps stealing the waiters' cache lines (widens window) --
    ths.emplace_back([&]{
      unsigned long long acc = 0;
      while(stop.load(std::memory_order_relaxed) == 0) {
        acc += notifier.num_waiters();
        tiny_pause(2);
      }
      g_sink = (unsigned)acc;
      ndone.fetch_add(1, std::memory_order_release);
    });

    // ------------------------- run the round -------------------------------
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    stop.store(1, std::memory_order_release);

    // ---- drain: with a correct notifier every parked waiter is still on the
    //      stack and must be woken by notify_all() ---------------------------
    const int  total    = (int)(W + NN + J + M);
    const auto deadline = clk::now() + drain_budget;

    while(ndone.load(std::memory_order_acquire) < total) {

      notifier.notify_all();

      if(clk::now() > deadline) {
        const size_t nw = notifier.num_waiters();
        std::fprintf(stderr,
          "  stuck: ndone=%d/%d still_parked(kWaiting)=%zu commits=%llu\n",
          ndone.load(std::memory_order_relaxed), total, nw,
          (unsigned long long)commits.load(std::memory_order_relaxed));
        if(nw != 0) {
          fail("lost wake-up: a waiter is still parked (state == kWaiting) although "
               "it was popped off the waiter stack and signalled - the signal was "
               "overwritten when the thread parked (kSignaled clobbered by kWaiting)");
        }
        fail("lost wake-up: a thread never returned from commit_wait() even though "
             "notify_all() is being issued continuously - it was signalled between "
             "being pushed onto the waiter stack and parking");
      }

      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    for(auto& t : ths) {
      t.join();
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier still reports committed (parked) waiters after every thread "
           "returned from the wait protocol");
    }

    // the notifier destructor asserts that pre-wait count / stack are clean
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

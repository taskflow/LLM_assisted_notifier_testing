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
// The test below stresses the two-phase wait protocol of tf::AtomicNotifier.
//
// The interesting window is:
//
//     prepare_wait(w);          <-- epoch is latched here
//        ....  <<< a notifier thread runs here >>>
//     commit_wait(w);           <-- must NOT block, the epoch already moved
//
// Four modes are exercised, one per round (round % 4):
//
//   0 STRICT_ONE : 1 waiter.  The waiter latches its epoch, then waits until
//                  the main thread has *already* performed notify_one() and
//                  only then enters commit_wait().  A correct implementation
//                  must return from commit_wait() immediately (stale epoch).
//   1 RACE       : 1 waiter.  The waiter dives into commit_wait() as soon as
//                  it has prepared; the notifier fires after a random tiny
//                  delay, so the notify lands anywhere between the epoch load
//                  and the futex sleep inside commit_wait().
//   2 STRICT_ALL : 3 waiters, all inside the window, woken with notify_all().
//   3 DEKKER     : classic predicate/notifier race: the notifier sets the
//                  predicate and notifies at a random point relative to
//                  prepare_wait(); the waiter must either observe the
//                  predicate (and cancel) or be woken by the notification.
//
// Any lost wake-up shows up as a thread stuck in commit_wait() (detected with
// a timeout + rescue notifications) and any bookkeeping error shows up as a
// non-zero waiter count at the end of a round.
// ---------------------------------------------------------------------------

using namespace std::chrono;

static inline void cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

template <typename P>
static bool spin_until(P p, milliseconds tmo) {
  const auto dl = steady_clock::now() + tmo;
  unsigned n = 0;
  while(!p()) {
    if((++n & 2047u) == 0u) {
      if(steady_clock::now() > dl) return p();
      std::this_thread::yield();
    }
    cpu_pause();
  }
  return true;
}

enum : int { MODE_STRICT_ONE = 0, MODE_RACE = 1, MODE_STRICT_ALL = 2, MODE_DEKKER = 3 };

static void run_round(int mode, unsigned seed) {

  const size_t NW    = 4;                              // notifier capacity
  const int    nwait = (mode == MODE_STRICT_ALL) ? 3 : 1;
  const int    M     = 200;                            // iterations per round

  tf::AtomicNotifier ec(NW);

  std::atomic<int> gen{0};        // iteration published by the main thread
  std::atomic<int> prepared{0};   // waiters that finished prepare_wait
  std::atomic<int> released{0};   // notify already issued for this iteration
  std::atomic<int> finished{0};   // waiters that finished this iteration
  std::atomic<int> pred{0};       // user predicate

  std::vector<std::thread> ts;
  ts.reserve(nwait);

  for(int i = 0; i < nwait; ++i) {
    ts.emplace_back([&, i] {
      const size_t w = static_cast<size_t>(i);
      for(int k = 1; k <= M; ++k) {

        if(!spin_until([&]{ return gen.load(std::memory_order_acquire) >= k; },
                       milliseconds(10000))) {
          return;   // main thread is stuck/failing; just leave
        }

        if(mode == MODE_DEKKER) {
          if(pred.load(std::memory_order_relaxed) == 0) {
            ec.prepare_wait(w);
            if(pred.load(std::memory_order_relaxed) != 0) {
              ec.cancel_wait(w);
            }
            else {
              ec.commit_wait(w);
            }
          }
        }
        else {
          ec.prepare_wait(w);
          prepared.fetch_add(1, std::memory_order_release);

          if(mode == MODE_STRICT_ONE || mode == MODE_STRICT_ALL) {
            // stay inside the prepare/commit window until the notification
            // has definitely been issued
            if(!spin_until([&]{ return released.load(std::memory_order_acquire) >= k; },
                           milliseconds(10000))) {
              ec.cancel_wait(w);   // give up cleanly
              return;
            }
          }
          // the notification (STRICT modes) already happened: commit_wait must
          // return without blocking
          ec.commit_wait(w);
        }

        finished.fetch_add(1, std::memory_order_release);
      }
    });
  }

  unsigned rng = seed | 1u;

  for(int k = 1; k <= M; ++k) {

    pred.store(0, std::memory_order_relaxed);
    prepared.store(0, std::memory_order_relaxed);
    finished.store(0, std::memory_order_relaxed);
    gen.store(k, std::memory_order_release);

    rng = rng * 1664525u + 1013904223u;

    if(mode == MODE_DEKKER) {
      const unsigned s = (rng >> 7) % 400u;
      for(unsigned t = 0; t < s; ++t) cpu_pause();
      pred.store(1, std::memory_order_relaxed);
      ec.notify_one();
    }
    else {
      if(!spin_until([&]{ return prepared.load(std::memory_order_acquire) == nwait; },
                     milliseconds(5000))) {
        for(auto& t : ts) t.detach();
        fail("prepare_wait did not complete (waiter blocked before commit_wait)");
      }
      if(mode == MODE_RACE) {
        const unsigned s = (rng >> 9) % 200u;
        for(unsigned t = 0; t < s; ++t) cpu_pause();
      }
      pred.store(1, std::memory_order_relaxed);
      if(mode == MODE_STRICT_ALL) ec.notify_all();
      else                        ec.notify_one();
      released.store(k, std::memory_order_release);
    }

    if(!spin_until([&]{ return finished.load(std::memory_order_acquire) == nwait; },
                   milliseconds(2000))) {
      // The waiter(s) should already be running: the notification was issued
      // after prepare_wait latched the epoch.  Try to rescue them so we can
      // terminate cleanly, but report the bug either way.
      bool rescued = false;
      const auto dl = steady_clock::now() + milliseconds(500);
      while(steady_clock::now() < dl) {
        ec.notify_one();
        ec.notify_all();
        std::this_thread::sleep_for(microseconds(200));
        if(finished.load(std::memory_order_acquire) == nwait) { rescued = true; break; }
      }
      for(auto& t : ts) t.detach();
      if(rescued) {
        fail("lost wake-up: commit_wait stayed blocked after a notify issued "
             "between prepare_wait and commit_wait (only an extra notify freed it)");
      }
      fail("deadlock: commit_wait never returned after a notify issued between "
           "prepare_wait and commit_wait");
    }
  }

  for(auto& t : ts) t.join();

  if(ec.num_waiters() != 0) {
    fail("waiter count corrupted: num_waiters() != 0 after all waiters returned");
  }

  // sanity check of the cancel path (must not disturb the waiter count)
  for(size_t w = 0; w < NW; ++w) {
    ec.prepare_wait(w);
    if(ec.num_waiters() == 0) {
      fail("prepare_wait did not register the waiter (num_waiters() == 0)");
    }
    ec.cancel_wait(w);
    if(ec.num_waiters() != 0) {
      fail("cancel_wait did not unregister the waiter (num_waiters() != 0)");
    }
  }
}

int main() {

  const auto t0 = steady_clock::now();
  const int MAX_ROUNDS = 400;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    if(steady_clock::now() - t0 > seconds(18)) break;
    run_round(r & 3, static_cast<unsigned>(r) * 2654435761u);
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

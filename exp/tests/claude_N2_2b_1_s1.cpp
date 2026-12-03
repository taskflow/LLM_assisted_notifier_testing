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
// Stress test for lost wakeups in tf::NonblockingNotifier.
//
// Phase A (deterministic accounting):
//   All N worker threads are driven into the *committed* waiter state
//   (verified with num_waiters() == N, i.e. every waiter is parked inside
//   _park with state == kWaiting).  Only then does the main thread notify
//   exactly K waiters.  We then require that
//     (a) at least K threads wake up  -> otherwise a wakeup was lost,
//     (b) at most  K threads wake up  -> otherwise the notifier over-notified,
//     (c) the remaining N-K parked threads are still woken by notify_all().
//   Every wait for progress is bounded by a timeout, so a lost wakeup shows up
//   as a detected failure instead of a hang.
//
// Phase B (racy two-phase protocol):
//   Threads use the documented predicate protocol
//     while(!pred) { prepare_wait; if(pred){cancel_wait;break;} commit_wait; }
//   while the main thread sets the predicate and notifies after a variable
//   delay, so notifications land in every window of the protocol (pre-wait
//   ticket held, committed on the stack, in between).  A correct notifier
//   guarantees every thread makes progress; a lost wakeup shows up as a
//   timeout.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

clk::time_point g_start;

double elapsed_s() {
  return std::chrono::duration<double>(clk::now() - g_start).count();
}

// Bounded wait: returns true if the predicate became true within timeout_ms.
template <typename F>
bool wait_until(F&& f, long timeout_ms) {
  auto t0 = clk::now();
  for(;;) {
    if(f()) return true;
    auto d = std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - t0).count();
    if(d > timeout_ms) {
      return f();   // last chance, avoids false positives from scheduling hiccups
    }
    std::this_thread::yield();
  }
}

constexpr long   TIMEOUT_MS      = 2500;   // per-step deadlock timeout
constexpr double PHASE_A_CUTOFF  = 7.0;    // seconds
constexpr double PHASE_B_CUTOFF  = 15.0;   // seconds
constexpr int    PHASE_A_ROUNDS  = 200;
constexpr int    PHASE_B_ROUNDS  = 3000;

} // namespace

int main() {

  g_start = clk::now();

  unsigned hc = std::thread::hardware_concurrency();
  size_t N = hc ? static_cast<size_t>(hc) : size_t(4);
  if(N < 4)  N = 4;
  if(N > 16) N = 16;

  int round = 0;

  // -------------------------------------------------------------------------
  // Phase A: exact wakeup accounting from the committed waiter state.
  // -------------------------------------------------------------------------
  {
    // local (not static) so that fail()/std::exit does not run ~Notifier
    // while other threads may still be parked.
    tf::NonblockingNotifier notifier(N);

    std::atomic<uint64_t> go{0};      // round ticket published by main
    std::atomic<uint64_t> woke{0};    // number of threads returned from commit_wait
    std::atomic<bool>     quit{false};

    std::vector<std::thread> threads;
    threads.reserve(N);

    for(size_t i=0; i<N; ++i) {
      threads.emplace_back([&, i]{
        uint64_t r = 1;
        for(;;) {
          while(go.load(std::memory_order_acquire) < r) {
            if(quit.load(std::memory_order_acquire)) return;
            std::this_thread::yield();
          }
          // The predicate is false by construction here (main only sets/notifies
          // after every thread is a committed waiter), so we go straight into
          // the committed waiter state.
          notifier.prepare_wait(i);
          notifier.commit_wait(i);
          woke.fetch_add(1, std::memory_order_acq_rel);
          ++r;
        }
      });
    }

    for(int i=0; i<PHASE_A_ROUNDS && elapsed_s() < PHASE_A_CUTOFF; ++i) {

      ++round;
      std::fprintf(stderr, "ROUND %d\n", round);

      woke.store(0, std::memory_order_relaxed);
      go.fetch_add(1, std::memory_order_release);

      // (1) force *all* threads into the committed waiter state
      if(!wait_until([&]{ return notifier.num_waiters() == N; }, TIMEOUT_MS)) {
        fail("threads failed to reach the committed waiter state in time "
             "(stuck in prepare_wait/commit_wait)");
      }

      size_t K;
      switch(i % 5) {
        case 0:  K = 1;     notifier.notify_one();   break;
        case 1:  K = 1;     notifier.notify_n(1);    break;
        case 2:  K = N/2;   notifier.notify_n(K);    break;
        case 3:  K = N-1;   notifier.notify_n(K);    break;
        default: K = N;     notifier.notify_all();   break;
      }

      // (2) timeout-based deadlock detection
      if(!wait_until([&]{ return woke.load(std::memory_order_acquire) >= K; }, TIMEOUT_MS)) {
        fail("lost wakeup: fewer committed waiters woke up than were notified");
      }

      // (3) exactly K threads must have woken up, not more
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      uint64_t w = woke.load(std::memory_order_acquire);
      if(w > K) {
        fail("over-notification: more committed waiters woke up than requested");
      }

      if(K < N) {
        if(notifier.num_waiters() != N - K) {
          fail("inconsistent waiting set: unexpected number of remaining committed waiters");
        }
        notifier.notify_all();
        if(!wait_until([&]{ return woke.load(std::memory_order_acquire) == N; }, TIMEOUT_MS)) {
          fail("lost wakeup: notify_all() failed to wake the remaining committed waiters");
        }
      }

      if(woke.load(std::memory_order_acquire) != N) {
        fail("unexpected wake count at the end of a round");
      }
    }

    // all threads are spinning on 'go' here (woke == N), so releasing them is safe
    quit.store(true, std::memory_order_release);
    for(auto& t : threads) t.join();
  }

  // -------------------------------------------------------------------------
  // Phase B: racy notifications against the full two-phase wait protocol.
  // -------------------------------------------------------------------------
  {
    tf::NonblockingNotifier notifier(N);

    std::atomic<uint64_t> go{0};
    std::atomic<int>      pred{0};
    std::atomic<uint64_t> done{0};
    std::atomic<bool>     quit{false};

    std::vector<std::thread> threads;
    threads.reserve(N);

    for(size_t i=0; i<N; ++i) {
      threads.emplace_back([&, i]{
        uint64_t r = 1;
        for(;;) {
          while(go.load(std::memory_order_acquire) < r) {
            if(quit.load(std::memory_order_acquire)) return;
            std::this_thread::yield();
          }
          while(pred.load() == 0) {
            notifier.prepare_wait(i);
            if(pred.load() != 0) {
              notifier.cancel_wait(i);
              break;
            }
            notifier.commit_wait(i);
          }
          done.fetch_add(1, std::memory_order_acq_rel);
          ++r;
        }
      });
    }

    for(int i=0; i<PHASE_B_ROUNDS && elapsed_s() < PHASE_B_CUTOFF; ++i) {

      ++round;
      std::fprintf(stderr, "ROUND %d\n", round);

      pred.store(0);
      done.store(0, std::memory_order_relaxed);
      go.fetch_add(1, std::memory_order_release);

      // variable delay: makes the notification land in different windows of
      // the wait protocol (pre-wait, committed, in-between)
      unsigned spin = static_cast<unsigned>((static_cast<unsigned>(i) * 7919u) % 3000u);
      volatile unsigned sink = 0;
      for(unsigned k=0; k<spin; ++k) { sink = sink + k; }
      (void)sink;

      if((i % 3) == 0) {
        notifier.notify_n(1);      // spurious poke while the predicate is false
      }

      pred.store(1);               // publish the predicate ...
      if(i % 2) {
        notifier.notify_n(N/2);
      }
      notifier.notify_all();       // ... then notify

      if(!wait_until([&]{ return done.load(std::memory_order_acquire) == N; }, TIMEOUT_MS)) {
        fail("lost wakeup: a waiter never returned from the two-phase wait protocol "
             "(deadlock detected by timeout)");
      }
    }

    quit.store(true, std::memory_order_release);
    for(auto& t : threads) t.join();
  }

  std::fprintf(stderr, "OK: %d rounds, no lost wakeup detected\n", round);
  return 0;
}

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
// helpers
// ---------------------------------------------------------------------------

#include <cstdint>

using clk = std::chrono::steady_clock;

static clk::time_point g_t0;

static inline double elapsed_s() {
  return std::chrono::duration<double>(clk::now() - g_t0).count();
}

static inline void spin_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __asm__ __volatile__("pause");
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#else
  std::this_thread::yield();
#endif
}

// spin until f() is true, bounded by 'secs'; returns false on timeout
template <typename F>
static bool wait_until(F f, double secs) {
  const auto deadline = clk::now() +
    std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(secs));
  unsigned spins = 0;
  while(!f()) {
    if((++spins & 0x3FFu) == 0u) {
      std::this_thread::yield();
      if(clk::now() > deadline) {
        return f();  // one final chance
      }
    }
    else {
      spin_pause();
    }
  }
  return true;
}

static inline uint32_t xrand(uint32_t& s) {
  s ^= s << 13; s ^= s >> 17; s ^= s << 5;
  return s;
}

// ---------------------------------------------------------------------------
// Scenario A: single waiter, notify_one() fired inside the
//             prepare_wait() -> commit_wait() window.
// ---------------------------------------------------------------------------

struct SharedA {
  std::atomic<int> iter     {0};   // iteration ticket published by the notifier
  std::atomic<int> stage    {0};   // waiter: prepare_wait() has been executed
  std::atomic<int> checked  {0};   // waiter: predicate re-checked (was false)
  std::atomic<int> notified {0};   // notifier: notify_*() has returned
  std::atomic<int> done     {0};   // waiter: commit/cancel returned
  std::atomic<int> pred     {0};   // the user-level predicate
  std::atomic<int> mode     {0};
  std::atomic<int> wdelay   {0};
  std::atomic<int> quit     {0};
};

static void waiterA(tf::NonblockingNotifier* nf, SharedA* s) {

  int cur = 0;

  for(;;) {

    // wait for the next iteration ticket
    for(;;) {
      int it = s->iter.load(std::memory_order_acquire);
      if(it != cur) { cur = it; break; }
      if(s->quit.load(std::memory_order_acquire)) return;
      spin_pause();
    }

    const int mode = s->mode.load(std::memory_order_relaxed);
    const int wd   = s->wdelay.load(std::memory_order_relaxed);

    // first (optimistic) predicate check - false by construction here
    if(s->pred.load(std::memory_order_seq_cst) == 0) {

      nf->prepare_wait(0);                              // ---- window opens
      s->stage.store(1, std::memory_order_release);

      if(mode == 0) {
        // Deterministic hit of the window: re-check the predicate *before* the
        // notifier is allowed to run (it waits for 'checked'), then let the
        // notifier complete notify_one(), and only then commit the wait.
        const int p = s->pred.load(std::memory_order_seq_cst);
        s->checked.store(1, std::memory_order_release);
        while(s->notified.load(std::memory_order_acquire) == 0) spin_pause();
        if(p) nf->cancel_wait(0);
        else  nf->commit_wait(0);                       // must not block
      }
      else if(mode == 1) {
        // Notifier fires before the re-check: the predicate must be visible.
        while(s->notified.load(std::memory_order_acquire) == 0) spin_pause();
        if(s->pred.load(std::memory_order_seq_cst)) nf->cancel_wait(0);
        else                                        nf->commit_wait(0);
      }
      else {
        // Racy variant: unsynchronized delay inside the window.
        for(int k = 0; k < wd; ++k) spin_pause();
        if(s->pred.load(std::memory_order_seq_cst)) nf->cancel_wait(0);
        else                                        nf->commit_wait(0);
      }
    }

    s->done.store(1, std::memory_order_release);        // ---- window closes
  }
}

// ---------------------------------------------------------------------------
// Scenario B: two waiters parked in the pre-wait stage, woken with
//             notify_all() / notify_n() / two notify_one() calls, all issued
//             strictly between their predicate re-check and commit_wait().
// ---------------------------------------------------------------------------

struct SharedB {
  std::atomic<int> iter     {0};
  std::atomic<int> checked  {0};
  std::atomic<int> notified {0};
  std::atomic<int> done     {0};
  std::atomic<int> pred     {0};
  std::atomic<int> quit     {0};
};

static void waiterB(tf::NonblockingNotifier* nf, SharedB* s, size_t wid) {

  int cur = 0;

  for(;;) {

    for(;;) {
      int it = s->iter.load(std::memory_order_acquire);
      if(it != cur) { cur = it; break; }
      if(s->quit.load(std::memory_order_acquire)) return;
      spin_pause();
    }

    nf->prepare_wait(wid);
    const int p = s->pred.load(std::memory_order_seq_cst);   // re-check: false
    s->checked.fetch_add(1, std::memory_order_release);

    // the notifier thread now fires inside our window
    while(s->notified.load(std::memory_order_acquire) == 0) spin_pause();

    if(p) nf->cancel_wait(wid);
    else  nf->commit_wait(wid);

    s->done.fetch_add(1, std::memory_order_release);
  }
}

// ---------------------------------------------------------------------------

int main() {

  g_t0 = clk::now();

  const double BUDGET   = 15.0;   // overall wall-clock budget
  const double TMO_WIN   = 5.0;   // waiter must reach the window
  const double TMO_WAKE  = 3.0;   // waiter must leave commit/cancel
  const int    ROUNDS    = 30;
  const int    ITERS_A   = 3000;
  const int    ITERS_B   = 1000;

  uint32_t rng = 0x9e3779b9u;

  for(int r = 1; r <= ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    if(elapsed_s() > BUDGET) break;

    // ---------------- scenario A ----------------
    {
      tf::NonblockingNotifier nf(2);
      SharedA s;
      std::thread w(waiterA, &nf, &s);

      for(int i = 1; i <= ITERS_A; ++i) {

        const int mode = (i - 1) % 4;   // 0: deterministic, 1: early, 2/3: racy
        const int m    = (mode == 3) ? 2 : mode;
        const int wd   = static_cast<int>(xrand(rng) % 64u);
        const int md   = static_cast<int>(xrand(rng) % 32u);

        s.pred.store(0, std::memory_order_relaxed);
        s.stage.store(0, std::memory_order_relaxed);
        s.checked.store(0, std::memory_order_relaxed);
        s.notified.store(0, std::memory_order_relaxed);
        s.done.store(0, std::memory_order_relaxed);
        s.mode.store(m, std::memory_order_relaxed);
        s.wdelay.store(wd, std::memory_order_relaxed);
        s.iter.store(i, std::memory_order_release);

        if(m == 0) {
          if(!wait_until([&]{ return s.checked.load(std::memory_order_acquire) == 1; },
                         TMO_WIN)) {
            fail("waiter never re-checked the predicate after prepare_wait()");
          }
        }
        else {
          if(!wait_until([&]{ return s.stage.load(std::memory_order_acquire) == 1; },
                         TMO_WIN)) {
            fail("waiter never reached the prepare_wait() stage");
          }
          for(int k = 0; k < md; ++k) spin_pause();
        }

        // predicate becomes true, then notify -- strictly inside the
        // prepare_wait()/commit_wait() window of the waiter
        s.pred.store(1, std::memory_order_seq_cst);
        nf.notify_one();
        s.notified.store(1, std::memory_order_release);

        if(!wait_until([&]{ return s.done.load(std::memory_order_acquire) == 1; },
                       TMO_WAKE)) {
          fail("lost wakeup: waiter never returned from commit_wait()/cancel_wait() "
               "although notify_one() was issued between prepare_wait() and commit_wait()");
        }

        if(nf.num_waiters() != 0) {
          fail("a waiter is still registered as waiting after being notified");
        }

        if((i & 0xFF) == 0 && elapsed_s() > BUDGET) break;
      }

      s.quit.store(1, std::memory_order_release);
      w.join();
    }

    if(elapsed_s() > BUDGET) break;

    // ---------------- scenario B ----------------
    {
      tf::NonblockingNotifier nf(4);
      SharedB s;
      std::thread w0(waiterB, &nf, &s, size_t(0));
      std::thread w1(waiterB, &nf, &s, size_t(1));

      for(int i = 1; i <= ITERS_B; ++i) {

        s.pred.store(0, std::memory_order_relaxed);
        s.checked.store(0, std::memory_order_relaxed);
        s.notified.store(0, std::memory_order_relaxed);
        s.done.store(0, std::memory_order_relaxed);
        s.iter.store(i, std::memory_order_release);

        if(!wait_until([&]{ return s.checked.load(std::memory_order_acquire) == 2; },
                       TMO_WIN)) {
          fail("waiters never re-checked the predicate after prepare_wait()");
        }

        s.pred.store(1, std::memory_order_seq_cst);
        switch(i % 3) {
          case 0:  nf.notify_all();                  break;
          case 1:  nf.notify_n(2);                   break;
          default: nf.notify_one(); nf.notify_one(); break;
        }
        s.notified.store(1, std::memory_order_release);

        if(!wait_until([&]{ return s.done.load(std::memory_order_acquire) == 2; },
                       TMO_WAKE)) {
          fail("lost wakeup: waiter(s) never returned from commit_wait() although the "
               "notification was issued between prepare_wait() and commit_wait()");
        }

        if(nf.num_waiters() != 0) {
          fail("a waiter is still registered as waiting after being notified");
        }

        if((i & 0xFF) == 0 && elapsed_s() > BUDGET) break;
      }

      s.quit.store(1, std::memory_order_release);
      w0.join();
      w1.join();
    }
  }

  return 0;
}

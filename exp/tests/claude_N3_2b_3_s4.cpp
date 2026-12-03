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

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;

static clk::time_point g_deadline;

static void spin_n(unsigned n) {
  for(volatile unsigned i = 0; i < n; ++i) { }
}

// a small assortment of delays used to slide the notification around inside
// the prepare_wait / commit_wait window
static void tiny_delay(unsigned k) {
  switch(k % 8u) {
    case 0: break;
    case 1: spin_n(16); break;
    case 2: spin_n(128); break;
    case 3: std::this_thread::yield(); break;
    case 4: spin_n(1024); break;
    case 5: std::this_thread::yield(); std::this_thread::yield(); break;
    case 6: std::this_thread::sleep_for(std::chrono::microseconds(1)); break;
    default: spin_n(4096); break;
  }
}

template <typename P>
static bool spin_until(P p, milliseconds limit) {
  const auto stop = clk::now() + limit;
  for(unsigned n = 0;; ++n) {
    if(p()) return true;
    if((n & 63u) == 63u) {
      if(clk::now() > stop) return false;
      std::this_thread::yield();
    }
  }
}

// ---------------------------------------------------------------------------
// Phase A/B/C: the notification is *forced* to land inside the window
// ---------------------------------------------------------------------------

struct WaitCtx {
  tf::NonblockingNotifier* nt {nullptr};
  std::atomic<unsigned> gen {0};        // iteration ticket
  std::atomic<int> in_window {0};       // #waiters known to be inside the window
  std::atomic<int> done {0};            // #waiters that came back
  std::atomic<int> pred {0};            // user predicate
  std::atomic<int> quit {0};
  int nwaiters {1};
};

static void abc_waiter(WaitCtx* C, size_t wid, unsigned salt) {

  unsigned mygen = 0;

  for(;;) {

    // wait for the next iteration (or shutdown)
    for(unsigned n = 0;; ++n) {
      if(C->quit.load(std::memory_order_acquire)) return;
      unsigned g = C->gen.load(std::memory_order_acquire);
      if(g != mygen) { mygen = g; break; }
      if((n & 63u) == 63u) std::this_thread::yield();
    }

    C->nt->prepare_wait(wid);

    if(C->pred.load(std::memory_order_seq_cst) != 0) {
      // cannot happen in this phase (the driver only sets the predicate once
      // every waiter has entered the window) but keep the protocol legal
      C->nt->cancel_wait(wid);
    }
    else {
      // ---- we are now strictly between prepare_wait and commit_wait ----
      C->in_window.fetch_add(1, std::memory_order_release);

      tiny_delay(salt + mygen);   // let the notifier hit this window

      C->nt->commit_wait(wid);
      // ------------------------------------------------------------------

      // returning from commit_wait implies a notification was issued, and the
      // predicate is always stored before any notification in this phase
      if(!spin_until([&]{ return C->pred.load(std::memory_order_seq_cst) != 0; },
                     milliseconds(2000))) {
        fail("commit_wait returned although no notification had been issued "
             "(predicate never became true)");
      }
    }

    C->done.fetch_add(1, std::memory_order_release);
  }
}

enum NotifyMode { NM_ONE, NM_ALL, NM_ONE_PER_WAITER };

static void run_forced_window_phase(int round, int nwaiters, NotifyMode mode,
                                    int iters, const char* name) {

  tf::NonblockingNotifier nt(static_cast<size_t>(nwaiters));

  WaitCtx C;
  C.nt = &nt;
  C.nwaiters = nwaiters;

  std::vector<std::thread> ts;
  for(int i = 0; i < nwaiters; ++i) {
    ts.emplace_back(abc_waiter, &C, static_cast<size_t>(i),
                    static_cast<unsigned>(i * 7 + round * 13));
  }

  for(int it = 0; it < iters; ++it) {

    C.pred.store(0, std::memory_order_relaxed);
    C.in_window.store(0, std::memory_order_relaxed);
    C.done.store(0, std::memory_order_relaxed);
    C.gen.fetch_add(1, std::memory_order_release);

    if(!spin_until([&]{ return C.in_window.load(std::memory_order_acquire) == nwaiters; },
                   milliseconds(5000))) {
      std::fprintf(stderr, "phase %s: only %d/%d waiters entered the window\n",
                   name, C.in_window.load(), nwaiters);
      fail("waiter(s) never returned from prepare_wait");
    }

    // every waiter sits between prepare_wait() and commit_wait() right now
    C.pred.store(1, std::memory_order_seq_cst);

    switch(mode) {
      case NM_ONE:            nt.notify_one(); break;
      case NM_ALL:            nt.notify_all(); break;
      case NM_ONE_PER_WAITER: for(int k = 0; k < nwaiters; ++k) nt.notify_one(); break;
    }

    if(!spin_until([&]{ return C.done.load(std::memory_order_acquire) == nwaiters; },
                   milliseconds(4000))) {
      std::fprintf(stderr, "phase %s: only %d/%d waiters woke up "
                           "(num_waiters=%zu)\n",
                   name, C.done.load(), nwaiters, nt.num_waiters());
      fail("lost wake-up: a waiter notified between prepare_wait and "
           "commit_wait stayed parked");
    }

    if(nt.num_waiters() != 0) {
      std::fprintf(stderr, "phase %s: num_waiters=%zu after everybody returned\n",
                   name, nt.num_waiters());
      fail("notifier still reports committed waiters although all waiters returned");
    }

    if(clk::now() > g_deadline) break;
  }

  C.quit.store(1, std::memory_order_release);
  C.gen.fetch_add(1, std::memory_order_release);
  for(auto& t : ts) t.join();
}

// ---------------------------------------------------------------------------
// Phase D: unsynchronized race on the window (needs the seq_cst fence)
// ---------------------------------------------------------------------------

struct RaceCtx {
  tf::NonblockingNotifier* nt {nullptr};
  std::atomic<unsigned> gen {0};
  std::atomic<int> pred {0};
  std::atomic<int> wdone {0};
  std::atomic<int> ndone {0};
  std::atomic<int> quit {0};
  std::atomic<unsigned> ndelay {0};
  std::atomic<unsigned> wdelay {0};
};

static bool race_next(RaceCtx* C, unsigned& mygen) {
  for(unsigned n = 0;; ++n) {
    if(C->quit.load(std::memory_order_acquire)) return false;
    unsigned g = C->gen.load(std::memory_order_acquire);
    if(g != mygen) { mygen = g; return true; }
    if((n & 63u) == 63u) std::this_thread::yield();
  }
}

static void race_waiter(RaceCtx* C) {

  unsigned mygen = 0;

  while(race_next(C, mygen)) {

    if(C->pred.load(std::memory_order_seq_cst) == 0) {

      C->nt->prepare_wait(0);

      if(C->pred.load(std::memory_order_seq_cst) != 0) {
        C->nt->cancel_wait(0);
      }
      else {
        spin_n(C->wdelay.load(std::memory_order_relaxed));
        C->nt->commit_wait(0);

        if(!spin_until([&]{ return C->pred.load(std::memory_order_seq_cst) != 0; },
                       milliseconds(2000))) {
          fail("commit_wait returned without any notification "
               "(predicate never became true)");
        }
      }
    }

    C->wdone.fetch_add(1, std::memory_order_release);
  }
}

static void race_notifier(RaceCtx* C) {

  unsigned mygen = 0;

  while(race_next(C, mygen)) {
    spin_n(C->ndelay.load(std::memory_order_relaxed));
    C->pred.store(1, std::memory_order_seq_cst);
    C->nt->notify_one();
    C->ndone.fetch_add(1, std::memory_order_release);
  }
}

static void run_race_phase(int round, int iters) {

  tf::NonblockingNotifier nt(1);

  RaceCtx C;
  C.nt = &nt;

  std::thread w(race_waiter, &C);
  std::thread n(race_notifier, &C);

  for(int it = 0; it < iters; ++it) {

    C.pred.store(0, std::memory_order_relaxed);
    C.wdone.store(0, std::memory_order_relaxed);
    C.ndone.store(0, std::memory_order_relaxed);
    C.ndelay.store(static_cast<unsigned>((it * 7 + round * 3) % 128),
                   std::memory_order_relaxed);
    C.wdelay.store(static_cast<unsigned>((it * 5) % 17),
                   std::memory_order_relaxed);
    C.gen.fetch_add(1, std::memory_order_release);

    if(!spin_until([&]{
         return C.wdone.load(std::memory_order_acquire) == 1 &&
                C.ndone.load(std::memory_order_acquire) == 1;
       }, milliseconds(4000))) {
      std::fprintf(stderr, "race phase: waiter=%d notifier=%d num_waiters=%zu\n",
                   C.wdone.load(), C.ndone.load(), nt.num_waiters());
      fail("lost wake-up in the prepare_wait/commit_wait race window: the "
           "waiter parked although the predicate was set and notify_one() ran");
    }

    if(nt.num_waiters() != 0) {
      fail("notifier still reports a committed waiter after the waiter returned");
    }

    if(clk::now() > g_deadline) break;
  }

  C.quit.store(1, std::memory_order_release);
  C.gen.fetch_add(1, std::memory_order_release);
  w.join();
  n.join();
}

// ---------------------------------------------------------------------------

int main() {

  g_deadline = clk::now() + std::chrono::seconds(15);

  int round = 0;

  while(clk::now() < g_deadline && round < 1000000) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    run_forced_window_phase(round, 1, NM_ONE, 100, "1-waiter/notify_one");
    if(clk::now() >= g_deadline) break;

    run_forced_window_phase(round, 4, NM_ALL, 60, "4-waiters/notify_all");
    if(clk::now() >= g_deadline) break;

    run_forced_window_phase(round, 4, NM_ONE_PER_WAITER, 60, "4-waiters/4x notify_one");
    if(clk::now() >= g_deadline) break;

    run_race_phase(round, 400);
  }

  std::fprintf(stderr, "no bug found after %d rounds\n", round);
  return 0;
}

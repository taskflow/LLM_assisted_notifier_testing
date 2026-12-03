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
// This test focuses on the two-phase wait protocol of NonblockingNotifier:
//
//    prepare_wait(wid);          // <-- thread becomes a "pre-waiter"
//    if(predicate) { cancel_wait(wid); ... }
//    commit_wait(wid);           // <-- thread parks
//
// The interesting window is *between* prepare_wait() and commit_wait(): a
// notifier that sets the predicate and calls notify_*() in that window must
// consume the pre-waiter ticket so that commit_wait() returns instead of
// parking forever.  Losing that wakeup is a silent deadlock, which the test
// detects as "commit_wait() never returned".
//
// All checks below only require *progress* (which a correct implementation
// guarantees), never a specific scheduling outcome, so spurious early returns
// from commit_wait() are accepted.
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static volatile unsigned g_sink = 0;

static inline void spin(unsigned n) {
  for(unsigned i=0; i<n; ++i) { g_sink = g_sink + 1u; }
}

static inline long ms_since(clk::time_point t0) {
  return (long)std::chrono::duration_cast<std::chrono::milliseconds>(clk::now()-t0).count();
}

// wait until v >= target, or timeout (ms); returns false on timeout
static bool wait_ge(std::atomic<int>& v, int target, long ms) {
  auto t0 = clk::now();
  while(v.load(std::memory_order_acquire) < target) {
    if(ms_since(t0) > ms) return false;
    std::this_thread::yield();
  }
  return true;
}

enum NKind { K_ONE, K_ALL };

static inline void do_notify(tf::NonblockingNotifier& nf, NKind k) {
  if(k == K_ONE) nf.notify_one();
  else           nf.notify_all();
}

// ---------------------------------------------------------------------------
// 1) strictly deterministic interleaving: the notification is issued while the
//    waiter is provably sitting between prepare_wait() and commit_wait().
//    Exactly one notify call is issued; commit_wait() must return.
// ---------------------------------------------------------------------------
static void strict_window(tf::NonblockingNotifier& nf, NKind kind) {

  std::atomic<int> pred{0}, armed{0}, released{0}, done{0};

  std::thread w([&]{
    const size_t wid = 0;
    if(pred.load(std::memory_order_seq_cst)) { done.store(1, std::memory_order_release); return; }
    nf.prepare_wait(wid);
    if(pred.load(std::memory_order_seq_cst)) {
      nf.cancel_wait(wid);
      done.store(1, std::memory_order_release);
      return;
    }
    armed.store(1, std::memory_order_release);                 // inside the window now
    while(released.load(std::memory_order_acquire) == 0) {      // stay in the window
      std::this_thread::yield();
    }
    nf.commit_wait(wid);                                       // must not block
    done.store(1, std::memory_order_release);
  });

  if(!wait_ge(armed, 1, 5000)) {
    fail("waiter never reached the prepare_wait/commit_wait window");
  }

  pred.store(1, std::memory_order_seq_cst);
  do_notify(nf, kind);                       // notify strictly inside the window
  released.store(1, std::memory_order_release);

  if(!wait_ge(done, 1, 3000)) {
    fail("lost wakeup: commit_wait() never returned although the predicate was set "
         "and notify was issued between prepare_wait() and commit_wait()");
  }

  w.join();

  if(nf.num_waiters() != 0) {
    fail("waiter still registered in the waiting set after commit_wait() returned");
  }
}

// ---------------------------------------------------------------------------
// 2) same as (1), but with an already committed (parked) sibling waiter, so the
//    notifier must choose the pre-waiter path while the waiter stack is
//    non-empty.
// ---------------------------------------------------------------------------
static void strict_window_with_parked_sibling(tf::NonblockingNotifier& nf, NKind kind) {

  std::atomic<int> predA{0}, predB{0};
  std::atomic<int> armedA{0}, armedB{0}, doneA{0}, doneB{0}, released{0};

  // B parks first (waiter id 1)
  std::thread tb([&]{
    const size_t wid = 1;
    nf.prepare_wait(wid);
    if(predB.load(std::memory_order_seq_cst)) {
      nf.cancel_wait(wid);
      doneB.store(1, std::memory_order_release);
      return;
    }
    armedB.store(1, std::memory_order_release);
    nf.commit_wait(wid);
    doneB.store(1, std::memory_order_release);
  });

  if(!wait_ge(armedB, 1, 5000)) {
    fail("sibling waiter never reached the prepare_wait/commit_wait window");
  }
  {
    // give B a bounded chance to actually park (not a correctness requirement)
    auto t0 = clk::now();
    while(nf.num_waiters() == 0 && doneB.load(std::memory_order_acquire) == 0 &&
          ms_since(t0) < 20) {
      std::this_thread::yield();
    }
  }

  // A enters the window (waiter id 0)
  std::thread ta([&]{
    const size_t wid = 0;
    nf.prepare_wait(wid);
    if(predA.load(std::memory_order_seq_cst)) {
      nf.cancel_wait(wid);
      doneA.store(1, std::memory_order_release);
      return;
    }
    armedA.store(1, std::memory_order_release);
    while(released.load(std::memory_order_acquire) == 0) {
      std::this_thread::yield();
    }
    nf.commit_wait(wid);
    doneA.store(1, std::memory_order_release);
  });

  if(!wait_ge(armedA, 1, 5000)) {
    fail("waiter never reached the prepare_wait/commit_wait window (sibling case)");
  }

  predA.store(1, std::memory_order_seq_cst);
  do_notify(nf, kind);                    // notify inside A's window
  released.store(1, std::memory_order_release);

  if(!wait_ge(doneA, 1, 3000)) {
    fail("lost wakeup: commit_wait() never returned for a pre-waiter notified in the "
         "prepare_wait/commit_wait window while another waiter was parked");
  }

  // now release B (it may still be parked)
  predB.store(1, std::memory_order_seq_cst);
  {
    auto t0 = clk::now();
    while(doneB.load(std::memory_order_acquire) == 0) {
      nf.notify_all();
      if(ms_since(t0) > 3000) {
        fail("committed (parked) waiter was never woken by notify_all()");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }

  ta.join();
  tb.join();

  if(nf.num_waiters() != 0) {
    fail("waiters still registered in the waiting set at the end of the round");
  }
}

// ---------------------------------------------------------------------------
// 3) racy single waiter: the notification is fired with a randomized tiny delay
//    right around the prepare_wait -> commit_wait transition, so it may land
//    before, during, or after the state transition.  Either way exactly one
//    notify must release the waiter.
// ---------------------------------------------------------------------------
static void racy_single(tf::NonblockingNotifier& nf, NKind kind, unsigned delay) {

  std::atomic<int> pred{0}, armed{0}, done{0};

  std::thread w([&]{
    const size_t wid = 0;
    nf.prepare_wait(wid);
    if(pred.load(std::memory_order_seq_cst)) {
      nf.cancel_wait(wid);
      done.store(1, std::memory_order_release);
      return;
    }
    armed.store(1, std::memory_order_release);
    nf.commit_wait(wid);
    done.store(1, std::memory_order_release);
  });

  if(!wait_ge(armed, 1, 5000)) {
    fail("waiter never reached the prepare_wait/commit_wait window (racy case)");
  }
  spin(delay);

  pred.store(1, std::memory_order_seq_cst);
  do_notify(nf, kind);

  if(!wait_ge(done, 1, 3000)) {
    fail("lost wakeup: single waiter never returned from commit_wait() after a notify "
         "racing with the prepare_wait/commit_wait transition");
  }

  w.join();
  if(nf.num_waiters() != 0) {
    fail("waiter still registered in the waiting set after the racy round");
  }
}

// ---------------------------------------------------------------------------
// 4) racy multi waiter with a single notify_all().  Every waiter either observes
//    the predicate (and cancels) or must be released by that one notify_all(),
//    no matter where it is in the two-phase protocol.
// ---------------------------------------------------------------------------
static void racy_multi_all(tf::NonblockingNotifier& nf, int nw, unsigned seed) {

  std::atomic<int> pred{0}, armed{0}, done{0};
  std::vector<std::thread> ts;
  ts.reserve((size_t)nw);

  for(int i=0; i<nw; ++i) {
    ts.emplace_back([&, i]{
      const size_t wid = (size_t)i;
      spin((seed + 37u*(unsigned)i) % 97u);
      nf.prepare_wait(wid);
      if(pred.load(std::memory_order_seq_cst)) {
        nf.cancel_wait(wid);
        done.fetch_add(1, std::memory_order_release);
        return;
      }
      armed.fetch_add(1, std::memory_order_release);
      nf.commit_wait(wid);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  if(!wait_ge(armed, 1, 5000)) {
    fail("no waiter reached the prepare_wait/commit_wait window (multi/all case)");
  }
  spin(seed % 64u);

  pred.store(1, std::memory_order_seq_cst);
  nf.notify_all();

  if(!wait_ge(done, nw, 5000)) {
    fail("lost wakeup: a single notify_all() issued after setting the predicate failed to "
         "release all waiters crossing the prepare_wait/commit_wait transition");
  }

  for(auto& t : ts) t.join();
  if(nf.num_waiters() != 0) {
    fail("waiters still registered in the waiting set after notify_all()");
  }
}

// ---------------------------------------------------------------------------
// 5) racy multi waiter with one notify_one() per waiter, all fired concurrently
//    around the transition window.  N waiters + N notify_one() calls (each
//    preceded by setting the predicate) must release everybody.
// ---------------------------------------------------------------------------
static void racy_multi_one(tf::NonblockingNotifier& nf, int nw, unsigned seed) {

  std::atomic<int> pred{0}, armed{0}, done{0};
  std::vector<std::thread> ts;
  ts.reserve((size_t)(2*nw));

  for(int i=0; i<nw; ++i) {
    ts.emplace_back([&, i]{
      const size_t wid = (size_t)i;
      spin((seed + 17u*(unsigned)i) % 61u);
      nf.prepare_wait(wid);
      if(pred.load(std::memory_order_seq_cst)) {
        nf.cancel_wait(wid);
        done.fetch_add(1, std::memory_order_release);
        return;
      }
      armed.fetch_add(1, std::memory_order_release);
      nf.commit_wait(wid);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  for(int i=0; i<nw; ++i) {
    ts.emplace_back([&, i]{
      auto t0 = clk::now();
      while(armed.load(std::memory_order_acquire) == 0 && ms_since(t0) < 5000) {
        std::this_thread::yield();
      }
      spin((seed + 53u*(unsigned)i) % 131u);
      pred.store(1, std::memory_order_seq_cst);
      nf.notify_one();
    });
  }

  if(!wait_ge(done, nw, 5000)) {
    fail("lost wakeup: waiters remained blocked in commit_wait() although one notify_one() "
         "per waiter was issued after setting the predicate");
  }

  for(auto& t : ts) t.join();
  if(nf.num_waiters() != 0) {
    fail("waiters still registered in the waiting set after notify_one() storm");
  }
}

// ---------------------------------------------------------------------------
// 6) sanity path: a fully committed (parked) waiter must be woken by notify.
//    Run after window rounds to make sure the interleaving did not corrupt the
//    internal state (stack / epoch).
// ---------------------------------------------------------------------------
static void park_then_notify(tf::NonblockingNotifier& nf) {

  std::atomic<int> pred{0}, armed{0}, done{0};

  std::thread w([&]{
    const size_t wid = 0;
    nf.prepare_wait(wid);
    if(pred.load(std::memory_order_seq_cst)) {
      nf.cancel_wait(wid);
      done.store(1, std::memory_order_release);
      return;
    }
    armed.store(1, std::memory_order_release);
    nf.commit_wait(wid);
    done.store(1, std::memory_order_release);
  });

  if(!wait_ge(armed, 1, 5000)) {
    fail("waiter never reached the window (park-then-notify case)");
  }
  {
    auto t0 = clk::now();
    while(nf.num_waiters() == 0 && done.load(std::memory_order_acquire) == 0 &&
          ms_since(t0) < 20) {
      std::this_thread::yield();
    }
  }

  pred.store(1, std::memory_order_seq_cst);
  nf.notify_one();

  if(!wait_ge(done, 1, 3000)) {
    fail("parked waiter was never woken by notify_one() after a window interleaving round "
         "(internal state likely corrupted)");
  }

  w.join();
  if(nf.num_waiters() != 0) {
    fail("waiter still registered after park-then-notify round");
  }
}

// ---------------------------------------------------------------------------
// 7) notify_n() coverage on the pre-waiter path.  notify_n() performs a single
//    compare_exchange_weak attempt, which is allowed to fail spuriously, so a
//    bounded number of retries is tolerated before declaring a bug.
// ---------------------------------------------------------------------------
static void notify_n_window(tf::NonblockingNotifier& nf) {

  std::atomic<int> pred{0}, armed{0}, released{0}, done{0};

  std::thread w([&]{
    const size_t wid = 0;
    nf.prepare_wait(wid);
    if(pred.load(std::memory_order_seq_cst)) {
      nf.cancel_wait(wid);
      done.store(1, std::memory_order_release);
      return;
    }
    armed.store(1, std::memory_order_release);
    while(released.load(std::memory_order_acquire) == 0) {
      std::this_thread::yield();
    }
    nf.commit_wait(wid);
    done.store(1, std::memory_order_release);
  });

  if(!wait_ge(armed, 1, 5000)) {
    fail("waiter never reached the window (notify_n case)");
  }

  pred.store(1, std::memory_order_seq_cst);
  nf.notify_n(1);                              // inside the window
  released.store(1, std::memory_order_release);

  auto t0 = clk::now();
  int retries = 0;
  while(done.load(std::memory_order_acquire) == 0) {
    long e = ms_since(t0);
    if(e > 3000) {
      fail("lost wakeup: commit_wait() never returned after notify_n() was issued in the "
           "prepare_wait/commit_wait window");
    }
    if(e > 200 && retries < 64) {
      nf.notify_n(1);
      ++retries;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    else {
      std::this_thread::yield();
    }
  }

  w.join();
  if(nf.num_waiters() != 0) {
    fail("waiter still registered after notify_n round");
  }
}

// ---------------------------------------------------------------------------

int main() {

  tf::NonblockingNotifier nf(8);

  const auto t_begin = clk::now();
  const int MAX_ROUNDS = 2000;
  const long BUDGET_MS = 15000;

  unsigned rng = 0x9e3779b9u;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    rng = rng * 1664525u + 1013904223u;
    unsigned d = (rng >> 11) % 192u;

    switch(r % 6) {
      case 0: strict_window(nf, K_ONE);                                            break;
      case 1: strict_window(nf, K_ALL);                                            break;
      case 2: racy_single(nf, ((d & 1u) ? K_ONE : K_ALL), d);                       break;
      case 3: racy_multi_all(nf, 4, rng);                                          break;
      case 4: racy_multi_one(nf, 4, rng);                                          break;
      case 5: strict_window_with_parked_sibling(nf, ((rng >> 5) & 1u) ? K_ONE : K_ALL); break;
    }

    if(r % 20 == 0) {
      park_then_notify(nf);
      notify_n_window(nf);
    }

    if(ms_since(t_begin) > BUDGET_MS) {
      break;
    }
  }

  if(nf.num_waiters() != 0) {
    fail("waiters remain registered at the end of the test");
  }

  std::fprintf(stderr, "no bug detected\n");
  return 0;
}

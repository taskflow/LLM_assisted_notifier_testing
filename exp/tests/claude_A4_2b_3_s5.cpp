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
// This test targets the two-phase wait protocol of tf::AtomicNotifier, i.e.
// the window between prepare_wait(w) and commit_wait(w).  A notifier call is
// deliberately interleaved into that window: the notifying thread is only
// allowed to touch the predicate / call notify_* *after* the waiting thread
// has returned from prepare_wait().  For a correct implementation this makes
// a lost wakeup impossible (the epoch bump happens after the epoch snapshot
// taken by prepare_wait), so commit_wait() must always return.  If it does
// not return within a generous timeout, we report a lost wakeup.
//
// Notifier objects are intentionally leaked (never destroyed) so that the
// destructor assertion of the notifier can never abort the process and mask
// the reason for a failure.
// ---------------------------------------------------------------------------

using Clock = std::chrono::steady_clock;

static std::atomic<int> g_sink{0};

static bool timed_wait_ge(std::atomic<int>& f, int target, int ms) {
  auto t0 = Clock::now();
  while(f.load(std::memory_order_acquire) < target) {
    if(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count() > ms) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

static void burn(int n) {
  for(int i = 0; i < n; ++i) {
    g_sink.fetch_add(1, std::memory_order_relaxed);
  }
}

// ---------------------------------------------------------------------------
// cheap deterministic invariants (single threaded)
// ---------------------------------------------------------------------------
static void scenario_invariants() {
  auto* nf = new tf::AtomicNotifier(2);          // leaked on purpose
  if(nf->size() != 2) {
    fail("size() does not report the number of waiter slots");
  }
  if(nf->num_waiters() != 0) {
    fail("num_waiters() is not 0 for a fresh notifier");
  }
  nf->prepare_wait(0);
  if(nf->num_waiters() != 1) {
    fail("num_waiters() is not 1 after a single prepare_wait()");
  }
  nf->cancel_wait(0);
  if(nf->num_waiters() != 0) {
    fail("num_waiters() is not 0 again after cancel_wait()");
  }
  // notify with no waiter must be a no-op that does not hang
  nf->notify_one();
  nf->notify_all();
  nf->notify_n(1);
}

// ---------------------------------------------------------------------------
// Scenario A: one waiter, one notifier, notify_one() strictly inside the
// prepare_wait / commit_wait window.  mode selects how wide the window is.
//   mode 0 : waiter races straight into commit_wait
//   mode 1 : yield
//   mode 2 : short spin
//   mode 3 : sleep, so the notify almost certainly lands inside the window
//   mode 4 : full handshake -> notify provably completes before commit_wait
// ---------------------------------------------------------------------------
static void scenario_window_single(int mode) {

  auto* nf = new tf::AtomicNotifier(1);          // leaked on purpose

  std::atomic<int> predicate{0};
  std::atomic<int> in_window{0};
  std::atomic<int> notified{0};
  std::atomic<int> woke{0};
  std::atomic<int> pred_invisible{0};
  std::atomic<int> handshake_timeout{0};

  std::thread waiter([&]{
    // predicate is false here, so we enter the two-phase wait
    nf->prepare_wait(0);
    in_window.store(1, std::memory_order_release);

    switch(mode) {
      case 0: break;
      case 1: std::this_thread::yield(); break;
      case 2: burn(3000); break;
      case 3: std::this_thread::sleep_for(std::chrono::microseconds(200)); break;
      default: {
        // wait until the notifier has completely finished notify_one()
        if(!timed_wait_ge(notified, 1, 2000)) {
          handshake_timeout.store(1, std::memory_order_relaxed);
        }
        break;
      }
    }

    // deliberately NOT re-checking the predicate here: the protocol must wake
    // us up because the notification was issued after prepare_wait()
    nf->commit_wait(0);

    // the predicate was set before the notification, it must become visible
    auto t0 = Clock::now();
    while(predicate.load(std::memory_order_seq_cst) == 0) {
      if(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count() > 500) {
        pred_invisible.store(1, std::memory_order_relaxed);
        break;
      }
      std::this_thread::yield();
    }
    woke.store(1, std::memory_order_release);
  });

  if(!timed_wait_ge(in_window, 1, 2000)) {
    fail("waiter never returned from prepare_wait()");
  }
  if(nf->num_waiters() == 0) {
    fail("num_waiters() is 0 although a waiter is inside the prepare_wait/commit_wait window");
  }

  // ---- the interleaved notifier call, inside the window ----
  predicate.store(1, std::memory_order_seq_cst);
  nf->notify_one();
  notified.store(1, std::memory_order_release);

  if(!timed_wait_ge(woke, 1, 2000)) {
    fail("lost wakeup: notify_one() issued between prepare_wait() and commit_wait() "
         "did not release commit_wait()");
  }
  waiter.join();

  if(handshake_timeout.load(std::memory_order_relaxed)) {
    fail("internal handshake timed out (notifier thread made no progress)");
  }
  if(pred_invisible.load(std::memory_order_relaxed)) {
    fail("predicate written before notify_one() was not visible after commit_wait() returned");
  }
}

// ---------------------------------------------------------------------------
// Scenario B: K waiters all inside the window, one notify_all() must wake all
// of them (the epoch bump happens after every epoch snapshot).
// ---------------------------------------------------------------------------
static void scenario_window_multi(int K, int round) {

  auto* nf = new tf::AtomicNotifier(K);          // leaked on purpose

  std::atomic<int> predicate{0};
  std::atomic<int> ready{0};
  std::atomic<int> woke{0};

  std::vector<std::thread> ts;
  ts.reserve(K);
  for(int i = 0; i < K; ++i) {
    ts.emplace_back([&, i]{
      nf->prepare_wait(i);
      ready.fetch_add(1, std::memory_order_release);
      // stagger the entry into commit_wait so that the notify_all() lands at
      // different points of the window for different waiters
      if(((i + round) & 1) == 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(100 * (i + 1)));
      }
      else {
        burn(500 * (i + 1));
      }
      nf->commit_wait(i);
      woke.fetch_add(1, std::memory_order_release);
    });
  }

  if(!timed_wait_ge(ready, K, 2000)) {
    fail("not all waiters returned from prepare_wait()");
  }
  if(static_cast<int>(nf->num_waiters()) < K) {
    fail("num_waiters() lost waiters registered by prepare_wait()");
  }

  predicate.store(1, std::memory_order_seq_cst);
  nf->notify_all();

  if(!timed_wait_ge(woke, K, 2000)) {
    fail("lost wakeup: notify_all() issued between prepare_wait() and commit_wait() "
         "did not release all waiters");
  }
  for(auto& t : ts) t.join();
}

// ---------------------------------------------------------------------------
// Scenario C: canonical producer/consumer usage, hammering the natural
// prepare_wait / commit_wait window without any handshake.  Any lost wakeup
// stalls the ping-pong and is detected by the producer's timeout.
// ---------------------------------------------------------------------------
static void scenario_pingpong(int iters) {

  auto* nf = new tf::AtomicNotifier(1);          // leaked on purpose

  std::atomic<int> item{0};
  std::atomic<int> stop{0};
  std::atomic<int> consumer_done{0};
  std::atomic<int> hang{0};

  std::thread consumer([&]{
    for(;;) {
      if(item.load(std::memory_order_seq_cst) == 1) {
        item.store(0, std::memory_order_seq_cst);
        continue;
      }
      if(stop.load(std::memory_order_seq_cst) != 0) {
        break;
      }
      nf->prepare_wait(0);
      if(item.load(std::memory_order_seq_cst) == 1 ||
         stop.load(std::memory_order_seq_cst) != 0) {
        nf->cancel_wait(0);
        continue;
      }
      nf->commit_wait(0);
    }
    consumer_done.store(1, std::memory_order_release);
  });

  for(int i = 0; i < iters; ++i) {
    item.store(1, std::memory_order_seq_cst);
    nf->notify_one();
    auto t0 = Clock::now();
    while(item.load(std::memory_order_seq_cst) != 0) {
      if(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count() > 2000) {
        hang.store(1, std::memory_order_relaxed);
        break;
      }
      std::this_thread::yield();
    }
    if(hang.load(std::memory_order_relaxed)) break;
  }

  const bool hung = (hang.load(std::memory_order_relaxed) != 0);

  stop.store(1, std::memory_order_seq_cst);
  nf->notify_all();

  if(hung) {
    // do not join: the consumer may be stuck inside commit_wait forever
    fail("lost wakeup: consumer stuck in commit_wait() although notify_one() was "
         "called after the predicate was set");
  }

  auto t0 = Clock::now();
  while(consumer_done.load(std::memory_order_acquire) == 0) {
    if(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count() > 2000) {
      fail("lost wakeup: consumer did not observe the shutdown predicate / final notify_all()");
    }
    std::this_thread::yield();
  }
  consumer.join();
}

// ---------------------------------------------------------------------------

int main() {

  const auto start    = Clock::now();
  const auto deadline = start + std::chrono::seconds(14);

  int round = 0;
  while(Clock::now() < deadline && round < 400) {
    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    scenario_invariants();
    scenario_window_single(round % 5);
    scenario_window_multi(3, round);
    scenario_pingpong(150);
  }

  return 0;
}

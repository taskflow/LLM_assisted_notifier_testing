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
// The key invariant this test enforces, in addition to "no lost wakeup":
//
//   prepare_wait() registers a waiter;  BOTH cancel_wait() and commit_wait()
//   must unregister it again.  Hence, once every waiter thread has been
//   joined (so its commit_wait() provably returned), num_waiters() must be 0
//   and the notifier must be destructible without tripping its own
//   destructor assertion.
//
// Notifiers are therefore *not* leaked: we check the count explicitly first
// (so we can report a readable reason) and only then destroy the object.
// ---------------------------------------------------------------------------

using Clock = std::chrono::steady_clock;

static std::atomic<int> g_sink{0};

static void burn(int n) {
  for(int i = 0; i < n; ++i) {
    g_sink.fetch_add(1, std::memory_order_relaxed);
  }
}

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

// All waiter threads have been joined at this point, so a correct notifier
// must already report zero waiters.  A small grace period is granted anyway so
// that no conceivable lazy-bookkeeping implementation is falsely accused.
static void check_drained_and_destroy(tf::AtomicNotifier* nf, const char* where) {
  auto t0 = Clock::now();
  size_t n = nf->num_waiters();
  while(n != 0) {
    if(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count() > 300) {
      std::fprintf(stderr, "  [%s] num_waiters() == %zu after all waiters were joined\n",
                   where, n);
      fail("waiter count leak: num_waiters() != 0 although every waiter has returned "
           "from commit_wait() (commit_wait does not release the waiter registered by "
           "prepare_wait)");
    }
    std::this_thread::yield();
    n = nf->num_waiters();
  }
  delete nf;   // must not trip the internal destructor assertion
}

// ---------------------------------------------------------------------------
// deterministic single-threaded invariants
// ---------------------------------------------------------------------------
static void scenario_invariants() {

  auto* nf = new tf::AtomicNotifier(2);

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

  // many balanced prepare/cancel pairs must not accumulate
  for(int i = 0; i < 64; ++i) {
    nf->prepare_wait(i & 1);
    nf->cancel_wait(i & 1);
  }
  if(nf->num_waiters() != 0) {
    fail("num_waiters() accumulated across balanced prepare_wait/cancel_wait pairs");
  }

  nf->notify_one();
  nf->notify_all();
  nf->notify_n(1);

  if(nf->num_waiters() != 0) {
    fail("notify_* changed the waiter count although there was no waiter");
  }

  check_drained_and_destroy(nf, "invariants");
}

// ---------------------------------------------------------------------------
// Scenario A: one waiter that really blocks in commit_wait(), woken by
// notify_one() issued inside the prepare_wait/commit_wait window.
// Checks (a) no lost wakeup, (b) predicate visibility, (c) the waiter slot is
// released again once commit_wait() returned.
// ---------------------------------------------------------------------------
static void scenario_window_single(int mode) {

  auto* nf = new tf::AtomicNotifier(1);

  std::atomic<int> predicate{0};
  std::atomic<int> in_window{0};
  std::atomic<int> notified{0};
  std::atomic<int> woke{0};
  std::atomic<int> pred_invisible{0};
  std::atomic<int> handshake_timeout{0};

  std::thread waiter([&]{
    nf->prepare_wait(0);
    in_window.store(1, std::memory_order_release);

    switch(mode) {
      case 0: break;
      case 1: std::this_thread::yield(); break;
      case 2: burn(3000); break;
      case 3: std::this_thread::sleep_for(std::chrono::microseconds(200)); break;
      default:
        // full handshake: the notification provably precedes commit_wait()
        if(!timed_wait_ge(notified, 1, 3000)) {
          handshake_timeout.store(1, std::memory_order_relaxed);
        }
        break;
    }

    nf->commit_wait(0);

    auto t0 = Clock::now();
    while(predicate.load(std::memory_order_seq_cst) == 0) {
      if(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count() > 1000) {
        pred_invisible.store(1, std::memory_order_relaxed);
        break;
      }
      std::this_thread::yield();
    }
    woke.store(1, std::memory_order_release);
  });

  if(!timed_wait_ge(in_window, 1, 3000)) {
    fail("waiter never returned from prepare_wait()");
  }
  if(nf->num_waiters() == 0) {
    fail("num_waiters() is 0 although a waiter is inside the prepare_wait/commit_wait window");
  }

  predicate.store(1, std::memory_order_seq_cst);
  nf->notify_one();
  notified.store(1, std::memory_order_release);

  if(!timed_wait_ge(woke, 1, 3000)) {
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

  // the decisive post-condition
  check_drained_and_destroy(nf, "window_single");
}

// ---------------------------------------------------------------------------
// Scenario B: K waiters inside the window, one notify_all() wakes all of them;
// afterwards the waiter count must be back to zero.
// ---------------------------------------------------------------------------
static void scenario_window_multi(int K, int round) {

  auto* nf = new tf::AtomicNotifier(K);

  std::atomic<int> ready{0};
  std::atomic<int> woke{0};

  std::vector<std::thread> ts;
  ts.reserve(K);
  for(int i = 0; i < K; ++i) {
    ts.emplace_back([&, i]{
      nf->prepare_wait(i);
      ready.fetch_add(1, std::memory_order_release);
      if(((i + round) & 1) == 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(80 * (i + 1)));
      }
      else {
        burn(500 * (i + 1));
      }
      nf->commit_wait(i);
      woke.fetch_add(1, std::memory_order_release);
    });
  }

  if(!timed_wait_ge(ready, K, 3000)) {
    fail("not all waiters returned from prepare_wait()");
  }
  if(static_cast<int>(nf->num_waiters()) < K) {
    fail("num_waiters() lost waiters registered by prepare_wait()");
  }

  nf->notify_all();

  if(!timed_wait_ge(woke, K, 3000)) {
    fail("lost wakeup: notify_all() issued between prepare_wait() and commit_wait() "
         "did not release all waiters");
  }
  for(auto& t : ts) t.join();

  check_drained_and_destroy(nf, "window_multi");
}

// ---------------------------------------------------------------------------
// Scenario C: canonical producer/consumer ping-pong.  Mixes cancel_wait() and
// commit_wait() exits; after the consumer joined, the count must be 0 again.
// ---------------------------------------------------------------------------
static void scenario_pingpong(int iters) {

  auto* nf = new tf::AtomicNotifier(1);

  std::atomic<int> item{0};
  std::atomic<int> stop{0};
  std::atomic<int> consumer_done{0};
  std::atomic<int> blocked{0};     // how often we really entered commit_wait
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
      blocked.fetch_add(1, std::memory_order_relaxed);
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
    if((i & 7) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));  // let it really block
    }
  }

  const bool hung = (hang.load(std::memory_order_relaxed) != 0);

  stop.store(1, std::memory_order_seq_cst);
  nf->notify_all();

  if(hung) {
    fail("lost wakeup: consumer stuck in commit_wait() although notify_one() was "
         "called after the predicate was set");
  }

  auto t0 = Clock::now();
  while(consumer_done.load(std::memory_order_acquire) == 0) {
    if(std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count() > 3000) {
      fail("lost wakeup: consumer did not observe the shutdown predicate / final notify_all()");
    }
    std::this_thread::yield();
  }
  consumer.join();

  check_drained_and_destroy(nf, "pingpong");
}

// ---------------------------------------------------------------------------
// Scenario D: one long-lived notifier shared by all rounds.  Even a tiny
// per-wakeup bookkeeping leak accumulates here and is reported with its
// magnitude, which makes the nature of the defect obvious.
// ---------------------------------------------------------------------------
static tf::AtomicNotifier* g_shared = nullptr;

static void scenario_shared(int round) {

  if(g_shared == nullptr) {
    g_shared = new tf::AtomicNotifier(2);
  }

  std::atomic<int> ready{0};
  std::atomic<int> done{0};

  std::thread w([&]{
    g_shared->prepare_wait(round & 1);
    ready.store(1, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::microseconds(100));
    g_shared->commit_wait(round & 1);
    done.store(1, std::memory_order_release);
  });

  if(!timed_wait_ge(ready, 1, 3000)) {
    fail("shared-notifier waiter never returned from prepare_wait()");
  }
  g_shared->notify_one();

  if(!timed_wait_ge(done, 1, 3000)) {
    fail("lost wakeup on the long-lived shared notifier");
  }
  w.join();

  size_t n = g_shared->num_waiters();
  if(n != 0) {
    std::fprintf(stderr, "  [shared] round %d: num_waiters() == %zu (expected 0)\n", round, n);
    fail("waiter count leak accumulates across rounds on a long-lived notifier: "
         "commit_wait() does not undo the registration made by prepare_wait()");
  }
}

// ---------------------------------------------------------------------------

int main() {

  const auto start    = Clock::now();
  const auto deadline = start + std::chrono::seconds(18);

  int round = 0;
  while(Clock::now() < deadline && round < 300) {
    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    scenario_invariants();
    scenario_window_single(round % 5);
    scenario_window_multi(3, round);
    scenario_pingpong(120);
    scenario_shared(round);
  }

  if(g_shared) {
    if(g_shared->num_waiters() != 0) {
      fail("long-lived notifier ends with a non-zero waiter count");
    }
    delete g_shared;
  }

  return 0;
}

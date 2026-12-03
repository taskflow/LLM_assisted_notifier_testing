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
// Test: interleave a notifier call in the window between prepare_wait() and
// commit_wait().
//
// Waiter protocol (as documented by the notifier):
//
//   if (predicate) return;
//   prepare_wait(i);
//   if (predicate) { cancel_wait(i); return; }
//   commit_wait(i);
//
// Notifier protocol:
//
//   predicate = true;
//   notify_all();
//
// With a correct (Dekker-style, seq_cst fenced) implementation at least one of
// the two sides must observe the other's store, therefore *every* waiter must
// always make progress: either it sees the predicate, or the notifier sees the
// waiter count and bumps the epoch.  A waiter that stays parked inside
// commit_wait() after the predicate was set and notify_all() was issued is a
// lost wakeup.
//
// The test also validates the bookkeeping invariant num_waiters() == 0 once
// every waiter has left the protocol (catches missing/duplicated
// increments/decrements in prepare_wait / cancel_wait / commit_wait).
// ---------------------------------------------------------------------------

using namespace std::chrono;

static constexpr int NW = 4;                 // number of waiter threads

static tf::AtomicNotifier*  g_nf = nullptr;  // intentionally leaked (see below)
static std::atomic<int>     g_round{0};      // round id published by main
static std::atomic<int>     g_stop{0};
static std::atomic<unsigned> g_pred{0};      // the user predicate
static std::atomic<int>     g_prepared{0};   // #waiters past prepare_wait
static std::atomic<int>     g_done{0};       // #waiters that finished a round
static std::atomic<int>     g_wspin{0};      // spin inside the critical window

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static void waiter_fn(int id) {
  int r = 0;
  for(;;) {
    // wait for the next round to be published
    while(g_round.load(std::memory_order_acquire) != r + 1) {
      if(g_stop.load(std::memory_order_acquire)) return;
      cpu_relax();
    }
    if(g_stop.load(std::memory_order_acquire)) return;
    ++r;

    if(g_pred.load(std::memory_order_relaxed) == 0) {

      g_nf->prepare_wait(id);

      // announce that we are inside the prepare_wait/commit_wait window
      g_prepared.fetch_add(1, std::memory_order_release);

      // widen the window a bit (varies per round and per thread) so the
      // notification can land before or after the second predicate check
      int s = g_wspin.load(std::memory_order_relaxed) * (id + 1);
      for(int i = 0; i < s; ++i) cpu_relax();

      if(g_pred.load(std::memory_order_relaxed) != 0) {
        g_nf->cancel_wait(id);
      }
      else {
        g_nf->commit_wait(id);   // must not block forever
      }
    }
    else {
      g_prepared.fetch_add(1, std::memory_order_release);
    }

    g_done.fetch_add(1, std::memory_order_release);
  }
}

int main() {

  // Heap allocated and never destroyed: exiting through fail() while a waiter
  // is still parked must not trip the destructor's assertion, which would hide
  // the real reason for the failure.
  g_nf = new tf::AtomicNotifier(NW);

  std::vector<std::thread> ts;
  ts.reserve(NW);
  for(int i = 0; i < NW; ++i) ts.emplace_back(waiter_fn, i);

  const auto t0     = steady_clock::now();
  const auto budget = seconds(12);
  const int  MAXR   = 30000;

  int round = 0;

  while(round < MAXR && (steady_clock::now() - t0) < budget) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    g_pred.store(0, std::memory_order_relaxed);
    g_prepared.store(0, std::memory_order_relaxed);
    g_done.store(0, std::memory_order_relaxed);

    const int mode = round % 3;
    g_wspin.store((mode == 2) ? (round % 17) : 0, std::memory_order_relaxed);

    // release the waiters into this round
    g_round.store(round, std::memory_order_release);

    if(mode == 0) {
      // Deterministic targeting: wait until every waiter has executed
      // prepare_wait(), i.e. it sits strictly inside the window, and only then
      // publish the predicate + notify.
      auto d = steady_clock::now() + milliseconds(500);
      while(g_prepared.load(std::memory_order_acquire) != NW) {
        if(steady_clock::now() > d) break;   // don't wedge on a slow machine
        cpu_relax();
      }
      if((round % 97) == 0) {
        // let the waiters really park inside commit_wait() before notifying
        std::this_thread::sleep_for(milliseconds(1));
      }
    }
    else {
      // Randomized scan of the window: the notification lands somewhere around
      // the waiter's state update / predicate re-check.
      int k = (round * 7919) % 512;
      for(int i = 0; i < k; ++i) cpu_relax();
    }

    g_pred.store(1, std::memory_order_relaxed);
    g_nf->notify_all();

    // Every waiter must leave the protocol.
    const auto dl = steady_clock::now() + seconds(5);
    int spins = 0;
    while(g_done.load(std::memory_order_acquire) != NW) {
      if(++spins < 20000) { cpu_relax(); continue; }
      if(steady_clock::now() > dl) {
        // Try to rescue the stuck waiter(s) with additional notifications so we
        // can report a precise reason (and, if possible, exit cleanly).
        bool rescued = false;
        for(int i = 0; i < 400 && !rescued; ++i) {
          g_nf->notify_all();
          std::this_thread::sleep_for(milliseconds(5));
          rescued = (g_done.load(std::memory_order_acquire) == NW);
        }
        if(rescued) {
          fail("lost wakeup: a waiter stayed parked in commit_wait() although "
               "the predicate was set and notify_all() was issued after "
               "prepare_wait() (only extra notifications released it)");
        }
        fail("deadlock: a waiter never returned from commit_wait() even after "
             "the predicate was set and notify_all() was called repeatedly");
      }
      std::this_thread::sleep_for(microseconds(200));
    }

    if(g_pred.load(std::memory_order_relaxed) != 1) {
      fail("predicate corrupted during round");
    }

    // All waiters have completed prepare_wait + (cancel_wait | commit_wait),
    // so the internal waiter counter must be back to zero.
    size_t nw = g_nf->num_waiters();
    if(nw != 0) {
      std::fprintf(stderr, "num_waiters() == %zu\n", nw);
      fail("waiter bookkeeping corrupted: num_waiters() != 0 after every "
           "waiter finished the prepare_wait/commit_wait protocol");
    }
  }

  g_stop.store(1, std::memory_order_release);
  for(auto& t : ts) t.join();

  std::fprintf(stderr, "completed %d rounds without detecting a bug\n", round);
  return 0;
}

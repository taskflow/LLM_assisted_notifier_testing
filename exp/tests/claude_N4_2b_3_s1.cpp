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
// Shared state
// ---------------------------------------------------------------------------

static tf::NonblockingNotifier* g_notifier = nullptr;   // leaked on purpose

static std::atomic<uint64_t> g_round     {0};   // main   -> waiter : start round r
static std::atomic<int>      g_mode      {0};   // main   -> waiter : scenario of round
static std::atomic<uint64_t> g_prepared  {0};   // waiter -> main   : prepare_wait() done
static std::atomic<uint64_t> g_notified  {0};   // main   -> waiter : notify() issued
static std::atomic<uint64_t> g_completed {0};   // waiter -> main   : round finished
static std::atomic<uint64_t> g_predicate {0};   // the user predicate
static std::atomic<bool>     g_quit      {false};

static volatile unsigned g_sink = 0;

static void busy_spin(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    g_sink = g_sink + 1;
  }
}

static bool wait_ge(std::atomic<uint64_t>& a, uint64_t v, int ms) {
  auto st = std::chrono::steady_clock::now();
  while(a.load(std::memory_order_acquire) < v) {
    if(std::chrono::steady_clock::now() - st > std::chrono::milliseconds(ms)) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

// three flavours of notification, all of which must consume a pre-waiter
static void do_notify(int kind) {
  switch(kind) {
    case 0: g_notifier->notify_one();  break;
    case 1: g_notifier->notify_all();  break;
    default: g_notifier->notify_n(1);  break;
  }
}

// ---------------------------------------------------------------------------
// The waiter thread (always waiter id 0)
// ---------------------------------------------------------------------------

static void waiter_fn() {

  const size_t wid = 0;

  for(uint64_t r = 1; ; ++r) {

    // wait until main starts round r
    while(g_round.load(std::memory_order_acquire) < r) {
      if(g_quit.load(std::memory_order_acquire)) return;
      std::this_thread::yield();
    }
    if(g_quit.load(std::memory_order_acquire)) return;

    const int mode = g_mode.load(std::memory_order_relaxed);

    if(mode == 0) {
      // ---------------------------------------------------------------
      // Deterministic hit of the prepare_wait -> commit_wait window.
      //
      // We enter the pre-waiting stage, tell the notifier thread that we
      // are parked *in the window*, and only continue to commit_wait()
      // after the notification has been issued.  The predicate is NOT
      // changed by the notifier here, i.e. this models a legitimate
      // (possibly spurious) notification that arrives while we are a
      // pre-waiter: the notification consumes our pre-wait ticket, so
      // commit_wait() must observe it and return immediately instead of
      // parking or spinning forever.
      // ---------------------------------------------------------------
      g_notifier->prepare_wait(wid);
      g_prepared.store(r, std::memory_order_release);

      while(g_notified.load(std::memory_order_acquire) < r) {
        std::this_thread::yield();
      }

      g_notifier->commit_wait(wid);   // must return promptly
    }
    else if(mode == 1) {
      // ---------------------------------------------------------------
      // Free race: the notifier sets the predicate and notifies at an
      // arbitrary point relative to our two-phase wait.  Every outcome
      // must lead to progress:
      //   * notify saw us as pre-waiter -> commit_wait returns at once
      //   * notify missed us            -> our re-check sees the predicate
      //   * notify saw us committed     -> we get unparked
      // ---------------------------------------------------------------
      for(;;) {
        if(g_predicate.load(std::memory_order_seq_cst) >= r) {
          break;                                  // predicate holds -> act
        }
        g_notifier->prepare_wait(wid);
        if(g_predicate.load(std::memory_order_seq_cst) >= r) {
          g_notifier->cancel_wait(wid);
          break;
        }
        g_notifier->commit_wait(wid);              // may return spuriously
      }
    }
    else {
      // ---------------------------------------------------------------
      // Control: commit first, get notified while genuinely parked.
      // ---------------------------------------------------------------
      g_notifier->prepare_wait(wid);
      g_prepared.store(r, std::memory_order_release);
      g_notifier->commit_wait(wid);
    }

    g_completed.store(r, std::memory_order_release);
  }
}

// ---------------------------------------------------------------------------

int main() {

  g_notifier = new tf::NonblockingNotifier(4);   // never destroyed on purpose

  std::thread w(waiter_fn);

  const uint64_t ROUNDS = 600;
  const auto     t0     = std::chrono::steady_clock::now();

  uint64_t seed = 0x9e3779b97f4a7c15ull;

  for(uint64_t r = 1; r <= ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)r);

    if(std::chrono::steady_clock::now() - t0 > std::chrono::seconds(15)) {
      break;                                     // stay well inside the budget
    }

    const int mode = static_cast<int>((r - 1) % 3);
    const int kind = static_cast<int>(((r - 1) / 3) % 3);

    g_mode.store(mode, std::memory_order_relaxed);
    g_round.store(r, std::memory_order_release);

    if(mode == 0) {
      // wait until the waiter is inside the prepare/commit window
      if(!wait_ge(g_prepared, r, 3000)) {
        fail("waiter never reached prepare_wait (mode 0)");
      }
      // *** the interleaved notification, right inside the window ***
      do_notify(kind);
      g_notified.store(r, std::memory_order_release);
    }
    else if(mode == 1) {
      // jitter so that the notification lands at varying points of the
      // prepare_wait / re-check / commit_wait sequence
      seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
      busy_spin(static_cast<unsigned>(seed % 4096u));
      g_predicate.store(r, std::memory_order_seq_cst);
      do_notify(kind);
    }
    else {
      if(!wait_ge(g_prepared, r, 3000)) {
        fail("waiter never reached prepare_wait (mode 2)");
      }
      // give the waiter a chance to become a committed (parked) waiter
      auto st = std::chrono::steady_clock::now();
      while(g_notifier->num_waiters() == 0 &&
            std::chrono::steady_clock::now() - st < std::chrono::milliseconds(50)) {
        std::this_thread::yield();
      }
      do_notify(kind);
    }

    if(!wait_ge(g_completed, r, 1500)) {
      if(mode == 0) {
        fail("commit_wait() did not return after a notification issued between "
             "prepare_wait() and commit_wait() (lost wake-up or livelock)");
      }
      else if(mode == 1) {
        fail("waiter stuck although the predicate was set and a notification "
             "was issued (racing prepare_wait/commit_wait window)");
      }
      else {
        fail("committed waiter was never woken up by the notification");
      }
    }
  }

  g_quit.store(true, std::memory_order_release);
  g_round.store(ROUNDS + 2, std::memory_order_release);
  w.join();

  return 0;
}

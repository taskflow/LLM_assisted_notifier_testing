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
// Target: the window between prepare_wait(w) and commit_wait(w).
//
// Protocol under test (as documented by the notifier):
//
//   waiter:                              notifier:
//     if (predicate) act();                predicate = true;
//     ec.prepare_wait(w);                  ec.notify(...);
//     if (predicate) { cancel_wait(w); act(); }
//     ec.commit_wait(w);
//
// A correct notifier guarantees that a notify() issued *anywhere* around the
// prepare_wait / predicate-check / commit_wait sequence can never be lost:
// either the waiter observes the predicate before committing, or commit_wait
// observes the epoch bump (or is woken from _state.wait()).
//
// This test drives exactly one waiter and one notifier through that window
// over and over, sliding the notify around inside the window with variable
// spin delays and four different interleaving modes:
//
//   mode 0: notify as soon as the waiter has entered prepare_wait
//   mode 1: notify after a variable delay inside the window
//   mode 2: notify blindly (pure race against prepare_wait itself)
//   mode 3: notify right when the waiter is about to enter commit_wait
//
// A lost wakeup shows up as the waiter never returning from commit_wait; the
// main thread detects that with a generous deadline, rescues the stuck thread
// with extra notifications, and reports the bug.
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static tf::AtomicNotifier* g_nf = nullptr;   // heap: never destroyed on failure

static std::atomic<unsigned> g_round{0};     // round id the workers should run
static std::atomic<int>      g_stop{0};

static std::atomic<int> g_pred{0};           // user predicate
static std::atomic<int> g_in_window{0};      // waiter is past prepare_wait
static std::atomic<int> g_pre_commit{0};     // waiter is about to commit_wait
static std::atomic<int> g_waiter_done{0};
static std::atomic<int> g_notifier_done{0};

static std::atomic<int> g_mode{0};
static std::atomic<int> g_wdelay{0};
static std::atomic<int> g_ndelay{0};
static std::atomic<int> g_use_all{0};

static std::atomic<int> g_pred_after{0};     // predicate seen after wait/cancel
static std::atomic<int> g_took_cancel{0};

static volatile int g_sink = 0;

static inline void spin(int n) {
  for (int i = 0; i < n; ++i) {
    g_sink = g_sink + 1;
  }
}

// bounded wait on a flag: spin, then yield until a small deadline
static bool wait_flag(std::atomic<int>& f, int spins, int ms) {
  for (int i = 0; i < spins; ++i) {
    if (f.load(std::memory_order_acquire)) return true;
  }
  auto dl = clk::now() + std::chrono::milliseconds(ms);
  while (clk::now() < dl) {
    if (f.load(std::memory_order_acquire)) return true;
    std::this_thread::yield();
  }
  return f.load(std::memory_order_acquire) != 0;
}

// wait until main publishes a new round; returns false when told to stop
static bool next_round(unsigned& last) {
  for (;;) {
    unsigned r = g_round.load(std::memory_order_acquire);
    if (r != last) { last = r; return true; }
    if (g_stop.load(std::memory_order_relaxed)) return false;
    std::this_thread::yield();
  }
}

static void waiter_fn() {
  unsigned last = 0;
  while (next_round(last)) {

    const int wd = g_wdelay.load(std::memory_order_relaxed);

    // fast path check (predicate is guaranteed false here by main)
    if (g_pred.load(std::memory_order_relaxed)) {
      // shouldn't happen; just record and finish the round
      g_pred_after.store(1, std::memory_order_relaxed);
      g_took_cancel.store(2, std::memory_order_relaxed);
      g_waiter_done.store(1, std::memory_order_release);
      continue;
    }

    g_nf->prepare_wait(0);

    // --- we are now inside the prepare_wait / commit_wait window ---
    g_in_window.store(1, std::memory_order_release);
    spin(wd);

    int cancelled;
    if (g_pred.load(std::memory_order_relaxed)) {
      g_nf->cancel_wait(0);
      cancelled = 1;
    }
    else {
      g_pre_commit.store(1, std::memory_order_release);
      g_nf->commit_wait(0);
      cancelled = 0;
    }
    // --- window closed ---

    // pairs with the seq_cst fence inside notify_*(): once the epoch bump (or
    // the predicate) has been observed, the predicate store must be visible.
    std::atomic_thread_fence(std::memory_order_seq_cst);

    g_took_cancel.store(cancelled, std::memory_order_relaxed);
    g_pred_after.store(g_pred.load(std::memory_order_relaxed), std::memory_order_relaxed);
    g_waiter_done.store(1, std::memory_order_release);
  }
}

static void notifier_fn() {
  unsigned last = 0;
  while (next_round(last)) {

    const int mode = g_mode.load(std::memory_order_relaxed);
    const int nd   = g_ndelay.load(std::memory_order_relaxed);
    const int all  = g_use_all.load(std::memory_order_relaxed);

    switch (mode) {
      case 0:  // right after the waiter enters the window
      case 1:  // somewhere inside the window
        wait_flag(g_in_window, 200000, 200);
        break;
      case 3:  // right at the commit_wait boundary
        wait_flag(g_pre_commit, 200000, 200);
        break;
      default: // mode 2: blind race with prepare_wait
        break;
    }

    if (mode == 1) spin(nd);
    else if (mode == 0) spin(nd & 3);

    // publish the predicate, then notify (notify_* begins with a seq_cst fence)
    g_pred.store(1, std::memory_order_relaxed);
    if (all) g_nf->notify_all();
    else     g_nf->notify_one();

    g_notifier_done.store(1, std::memory_order_release);
  }
}

int main() {

  g_nf = new tf::AtomicNotifier(4);   // only index 0 is used

  std::thread tw(waiter_fn);
  std::thread tn(notifier_fn);

  const unsigned MAXR = 8000;
  const auto     T0   = clk::now();
  const auto     BUDGET = std::chrono::seconds(15);

  unsigned rng = 0x9e3779b9u;

  for (unsigned r = 1; r <= MAXR; ++r) {

    if (clk::now() - T0 > BUDGET) break;

    std::fprintf(stderr, "ROUND %u\n", r);

    if (g_nf->num_waiters() != 0) {
      g_stop.store(1, std::memory_order_relaxed);
      fail("waiter count not zero at the beginning of a round");
    }

    // pick the interleaving for this round
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    unsigned wd, nd;
    if (r & 1u) { wd = rng % 64u; nd = (rng >> 8) % 48u; }
    else        { wd = (r / 8u) % 64u; nd = (r / 512u) % 48u; }

    g_pred.store(0, std::memory_order_relaxed);
    g_in_window.store(0, std::memory_order_relaxed);
    g_pre_commit.store(0, std::memory_order_relaxed);
    g_waiter_done.store(0, std::memory_order_relaxed);
    g_notifier_done.store(0, std::memory_order_relaxed);
    g_pred_after.store(-1, std::memory_order_relaxed);
    g_took_cancel.store(-1, std::memory_order_relaxed);
    g_mode.store(int(r % 4u), std::memory_order_relaxed);
    g_wdelay.store(int(wd), std::memory_order_relaxed);
    g_ndelay.store(int(nd), std::memory_order_relaxed);
    g_use_all.store((r & 4u) ? 1 : 0, std::memory_order_relaxed);

    g_round.store(r, std::memory_order_release);   // GO

    // ---- wait for the round to complete, with a generous deadline ----
    bool ok = false;
    auto dl = clk::now() + std::chrono::milliseconds(1500);
    for (int i = 0; ; ++i) {
      if (g_waiter_done.load(std::memory_order_acquire) &&
          g_notifier_done.load(std::memory_order_acquire)) { ok = true; break; }
      if (clk::now() > dl) break;
      if (i < 2000) std::this_thread::yield();
      else std::this_thread::sleep_for(std::chrono::microseconds(100));
    }

    if (!ok) {
      // The waiter is (most likely) stuck inside commit_wait: the notification
      // issued during the prepare_wait/commit_wait window was lost. Rescue it
      // with additional notifications so the process can shut down cleanly.
      for (int i = 0; i < 1000 && !g_waiter_done.load(std::memory_order_acquire); ++i) {
        g_nf->notify_one();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      if (!g_notifier_done.load(std::memory_order_acquire)) {
        g_stop.store(1, std::memory_order_relaxed);
        fail("notifier thread did not complete notify() within the deadline");
      }
      g_stop.store(1, std::memory_order_relaxed);
      fail("waiter never returned: notification issued between prepare_wait "
           "and commit_wait was lost (waiter blocked in commit_wait)");
    }

    if (g_pred_after.load(std::memory_order_relaxed) != 1) {
      g_stop.store(1, std::memory_order_relaxed);
      fail("waiter resumed without observing the predicate set by the notifier");
    }

    if (g_nf->num_waiters() != 0) {
      g_stop.store(1, std::memory_order_relaxed);
      fail("waiter count not restored to zero after cancel_wait/commit_wait");
    }
  }

  g_stop.store(1, std::memory_order_relaxed);
  tw.join();
  tn.join();

  if (g_nf->num_waiters() != 0) {
    fail("waiter count not zero at the end of the test");
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

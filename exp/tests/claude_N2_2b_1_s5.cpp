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
// Lost-wakeup stress test for tf::NonblockingNotifier
//
// Every round:
//   (1) all W waiter threads are driven into the *committed* waiter state
//       (verified via num_waiters() == W, i.e. every waiter is pushed onto the
//       waiter stack AND parked with state == kWaiting),
//   (2) exactly one notification event of a known size is issued
//       (notify_one / notify_n(k) / notify_all / concurrent notify_one /
//        concurrent notify_all),
//   (3) the test asserts that *exactly* the expected number of threads wake up
//       -- not fewer (lost wakeup / deadlock, caught by a timeout) and not
//       more (spurious wakeup / double pop, caught by a grace period plus a
//       re-inspection of the committed-waiter count),
//   (4) the remaining waiters are drained with notify_all() so that the
//       notifier is left in a clean state for the next round.
//
// All blocking waits in the driver are bounded by both a per-wait timeout and
// a global hard deadline, so a real deadlock is reported as a DETECTED bug
// instead of hanging the harness.
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static constexpr size_t W = 8;   // number of waiter threads
static constexpr size_t K = 8;   // number of helper (notifier) threads

static tf::NonblockingNotifier* g_notifier = nullptr;  // intentionally leaked

static std::atomic<int>  g_go{0};             // gate for waiter threads
static std::atomic<int>  g_ngo{0};            // gate for helper threads
static std::atomic<int>  g_woke{0};           // wakeups observed this round
static std::atomic<int>  g_helpers_done{0};   // helpers finished this round
static std::atomic<int>  g_active{0};         // helpers that must notify
static std::atomic<int>  g_mode{0};           // notification mode
static std::atomic<bool> g_stop{false};
static std::atomic<bool> g_pred{false};       // wait predicate: always false

static clk::time_point g_hard_deadline;

static char g_msg[512];

template <typename F>
static bool spin_until(F&& f, double secs) {
  auto d = clk::now() + std::chrono::duration<double>(secs);
  if(d > g_hard_deadline) {
    d = g_hard_deadline;
  }
  for(int i = 0; ; ++i) {
    if(f()) {
      return true;
    }
    if(clk::now() > d) {
      return f();   // final chance, avoids boundary flakiness
    }
    if((i & 127) == 127) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
}

// wait until the gate reaches "round"; returns false if we must stop
static bool gate_wait(std::atomic<int>& gate, int round) {
  int cur = gate.load(std::memory_order_acquire);
  while(cur < round) {
    gate.wait(cur, std::memory_order_acquire);
    cur = gate.load(std::memory_order_acquire);
  }
  return !g_stop.load(std::memory_order_acquire);
}

static void waiter_main(size_t wid) {
  int round = 1;
  for(;;) {
    if(!gate_wait(g_go, round)) {
      return;
    }
    // canonical two-phase wait protocol
    g_notifier->prepare_wait(wid);
    if(g_pred.load(std::memory_order_seq_cst)) {   // never true in this test
      g_notifier->cancel_wait(wid);
    }
    else {
      g_notifier->commit_wait(wid);                // parks here
    }
    g_woke.fetch_add(1, std::memory_order_seq_cst);
    ++round;
  }
}

static void helper_main(int id) {
  int round = 1;
  for(;;) {
    if(!gate_wait(g_ngo, round)) {
      return;
    }
    const int mode   = g_mode.load(std::memory_order_seq_cst);
    const int active = g_active.load(std::memory_order_seq_cst);
    if(id < active) {
      if(mode == 3) {
        g_notifier->notify_one();
      }
      else if(mode == 4) {
        g_notifier->notify_all();
      }
    }
    g_helpers_done.fetch_add(1, std::memory_order_seq_cst);
    ++round;
  }
}

int main() {

  const auto start = clk::now();
  g_hard_deadline  = start + std::chrono::seconds(21);
  const auto round_budget = std::chrono::milliseconds(11000);

  g_notifier = new tf::NonblockingNotifier(W);

  std::vector<std::thread> threads;
  threads.reserve(W + K);
  for(size_t i = 0; i < W; ++i) {
    threads.emplace_back(waiter_main, i);
  }
  for(size_t i = 0; i < K; ++i) {
    threads.emplace_back(helper_main, static_cast<int>(i));
  }

  const int MAX_ROUNDS = 4000;
  int completed = 0;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    if(clk::now() - start > round_budget) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    // ---- phase 1: drive every waiter into the committed waiter state ------
    g_woke.store(0, std::memory_order_seq_cst);
    g_go.store(r, std::memory_order_release);
    g_go.notify_all();

    if(!spin_until([]{ return g_notifier->num_waiters() == W; }, 3.0)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: timeout -- only %zu of %zu threads reached the committed "
        "waiter state (waiter stuck in prepare_wait/commit_wait)",
        r, g_notifier->num_waiters(), W);
      fail(g_msg);
    }
    if(g_woke.load(std::memory_order_seq_cst) != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: %d thread(s) returned from commit_wait before any "
        "notification was issued", r, g_woke.load());
      fail(g_msg);
    }

    // ---- phase 2: issue exactly one notification event --------------------
    const int mode = r % 5;
    int expected = 0;
    int nparam   = 0;      // k for notify_n
    int active   = 0;      // number of helper threads that notify
    const char* what = "";

    switch(mode) {
      case 0:
        expected = 1;
        what = "notify_one()";
        break;
      case 1:
        nparam   = 1 + (r / 5) % static_cast<int>(W - 1);   // 1 .. W-1
        expected = nparam;
        what = "notify_n(k)";
        break;
      case 2:
        expected = static_cast<int>(W);
        what = "notify_all()";
        break;
      case 3:
        active   = 1 + (r / 5) % static_cast<int>(W);       // 1 .. W
        expected = active;
        what = "concurrent notify_one()";
        break;
      default:
        active   = 1 + (r / 5) % static_cast<int>(K);       // 1 .. K
        expected = static_cast<int>(W);
        what = "concurrent notify_all()";
        break;
    }

    g_mode.store(mode, std::memory_order_seq_cst);
    g_active.store(active, std::memory_order_seq_cst);
    g_helpers_done.store(0, std::memory_order_seq_cst);
    g_ngo.store(r, std::memory_order_release);
    g_ngo.notify_all();

    if(mode == 0) {
      g_notifier->notify_one();
    }
    else if(mode == 1) {
      g_notifier->notify_n(static_cast<size_t>(nparam));
    }
    else if(mode == 2) {
      g_notifier->notify_all();
    }

    if(!spin_until([]{
         return g_helpers_done.load(std::memory_order_seq_cst) ==
                static_cast<int>(K);
       }, 3.0)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: timeout -- notifier threads did not finish (%d of %zu) "
        "while performing %s", r, g_helpers_done.load(), K, what);
      fail(g_msg);
    }

    // ---- phase 3: exactly `expected` threads must wake up -----------------
    if(!spin_until([&]{
         return g_woke.load(std::memory_order_seq_cst) >= expected;
       }, 3.0)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: LOST WAKEUP -- %s should have woken %d thread(s) but only "
        "%d woke within the timeout (%zu still parked as committed waiters)",
        r, what, expected, g_woke.load(), g_notifier->num_waiters());
      fail(g_msg);
    }

    // grace period: give any surplus wakeup a chance to show up
    std::this_thread::sleep_for(std::chrono::milliseconds(1));

    if(g_woke.load(std::memory_order_seq_cst) != expected) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: SPURIOUS WAKEUP -- %s woke %d thread(s), expected exactly "
        "%d", r, what, g_woke.load(), expected);
      fail(g_msg);
    }

    const size_t remaining = g_notifier->num_waiters();
    if(remaining != W - static_cast<size_t>(expected)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: after %s the notifier reports %zu committed waiters, "
        "expected %zu (a waiter was signaled/dropped without being counted)",
        r, what, remaining, W - static_cast<size_t>(expected));
      fail(g_msg);
    }

    // ---- phase 4: drain the remaining waiters -----------------------------
    g_notifier->notify_all();

    if(!spin_until([]{
         return g_woke.load(std::memory_order_seq_cst) >= static_cast<int>(W);
       }, 3.0)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: LOST WAKEUP on drain -- notify_all() left %zu committed "
        "waiter(s) parked; only %d of %zu threads woke",
        r, g_notifier->num_waiters(), g_woke.load(), W);
      fail(g_msg);
    }
    if(g_woke.load(std::memory_order_seq_cst) != static_cast<int>(W)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: drain woke %d thread(s), expected exactly %zu",
        r, g_woke.load(), W);
      fail(g_msg);
    }
    if(g_notifier->num_waiters() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: %zu committed waiter(s) remain after draining everything",
        r, g_notifier->num_waiters());
      fail(g_msg);
    }

    completed = r;
  }

  // ---- shutdown ----------------------------------------------------------
  g_stop.store(true, std::memory_order_relaxed);
  g_go.store(completed + 1, std::memory_order_release);
  g_go.notify_all();
  g_ngo.store(completed + 1, std::memory_order_release);
  g_ngo.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "no bug found after %d round(s)\n", completed);
  // g_notifier intentionally not deleted: avoids running its destructor
  // assertion on abnormal exit paths.
  return 0;
}

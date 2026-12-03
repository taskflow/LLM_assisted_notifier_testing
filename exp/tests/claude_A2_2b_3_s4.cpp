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

static inline void spin(int n) { for (volatile int i = 0; i < n; ++i) { } }

static inline double secs_since(clk::time_point t0) {
  return std::chrono::duration<double>(clk::now() - t0).count();
}

// wait until f >= want, bounded by sec seconds
static bool await(std::atomic<int>& f, int want, double sec) {
  auto t0 = clk::now();
  int s = 0;
  while (f.load(std::memory_order_acquire) < want) {
    if (secs_since(t0) > sec) return false;
    if (++s < 4096) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  return true;
}

// last-ditch attempt to unblock stuck waiters (used only after a failure was
// already observed, so that we can join threads before reporting)
static bool rescue(tf::AtomicNotifier& ec, std::atomic<int>& f, int want, double sec) {
  auto t0 = clk::now();
  while (f.load(std::memory_order_acquire) < want) {
    ec.notify_all();
    if (secs_since(t0) > sec) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(500));
  }
  return true;
}

static void join_or_fail(tf::AtomicNotifier& ec, std::atomic<int>& f, int want,
                         std::vector<std::thread>& ts, const char* why) {
  if (await(f, want, 3.0)) {
    for (auto& t : ts) t.join();
    return;
  }
  bool ok = rescue(ec, f, want, 1.5);
  if (!ok) {
    for (auto& t : ts) t.detach();
    fail(why);
  }
  for (auto& t : ts) t.join();
  fail(why);   // it only woke up because of the extra notify_all -> wakeup was lost
}

static void check_idle(tf::AtomicNotifier& ec, const char* where) {
  if (ec.num_waiters() != 0) {
    std::fprintf(stderr, "waiter count = %zu after %s\n", ec.num_waiters(), where);
    fail("nonzero waiter count after every waiter left prepare/commit protocol");
  }
}

// ---------------------------------------------------------------------------
// Scenario 1: the notification is issued *strictly inside* the window between
// the (failed) predicate re-check and commit_wait.
// ---------------------------------------------------------------------------
static void scenario_window(tf::AtomicNotifier& ec, int round) {
  std::atomic<int> pred{0}, checked{0}, done{0};
  const int wcase = round % 4;          // waiter delay inside the window
  const int ncase = (round / 4) % 4;    // notifier delay inside the window

  std::vector<std::thread> ts;
  ts.emplace_back([&]{
    if (pred.load(std::memory_order_seq_cst)) {          // fast path
      done.store(1, std::memory_order_release);
      return;
    }
    ec.prepare_wait(0);
    if (pred.load(std::memory_order_seq_cst)) {          // predicate re-check
      ec.cancel_wait(0);
      done.store(1, std::memory_order_release);
      return;
    }
    // ---- window opens here: tell the notifier to fire right now ----
    checked.store(1, std::memory_order_release);
    if (wcase == 3) std::this_thread::sleep_for(std::chrono::microseconds(200));
    else            spin(wcase * 64);
    ec.commit_wait(0);                                   // must not block forever
    done.store(1, std::memory_order_release);
  });

  std::thread ntf([&]{
    while (checked.load(std::memory_order_acquire) == 0) std::this_thread::yield();
    if (ncase == 3) std::this_thread::sleep_for(std::chrono::microseconds(200));
    else            spin(ncase * 64);
    pred.store(1, std::memory_order_seq_cst);
    if (round & 1) ec.notify_one();
    else           ec.notify_all();
  });
  ntf.join();

  join_or_fail(ec, done, 1, ts,
    "commit_wait did not return although the notification was issued between "
    "prepare_wait and commit_wait (lost wakeup)");

  check_idle(ec, "scenario_window");
}

// ---------------------------------------------------------------------------
// Scenario 2: the notification lands between prepare_wait and the predicate
// re-check; the waiter must see the predicate and cancel_wait must restore the
// waiter count.
// ---------------------------------------------------------------------------
static void scenario_cancel(tf::AtomicNotifier& ec, int round) {
  std::atomic<int> pred{0}, prepared{0}, notified{0}, done{0}, sawpred{0};

  std::vector<std::thread> ts;
  ts.emplace_back([&]{
    ec.prepare_wait(1);
    prepared.store(1, std::memory_order_release);
    // stay inside the window until the notifier finished notifying
    while (notified.load(std::memory_order_acquire) == 0) std::this_thread::yield();
    if (pred.load(std::memory_order_seq_cst)) {
      sawpred.store(1, std::memory_order_relaxed);
      ec.cancel_wait(1);
    }
    else {
      ec.commit_wait(1);   // epoch already bumped -> must return immediately
    }
    done.store(1, std::memory_order_release);
  });

  std::thread ntf([&]{
    while (prepared.load(std::memory_order_acquire) == 0) std::this_thread::yield();
    pred.store(1, std::memory_order_seq_cst);
    if (round & 1) ec.notify_all();
    else           ec.notify_one();
    notified.store(1, std::memory_order_release);
  });
  ntf.join();

  join_or_fail(ec, done, 1, ts,
    "waiter blocked inside the prepare_wait/commit_wait window even though the "
    "notification had already been delivered");

  if (sawpred.load(std::memory_order_relaxed) == 0) {
    fail("predicate stored before notify() was not visible to the waiter "
         "after the notification (missing ordering)");
  }
  check_idle(ec, "scenario_cancel");
}

// ---------------------------------------------------------------------------
// Scenario 3: several waiters all sit in the window, one notify_all must free
// all of them.
// ---------------------------------------------------------------------------
static void scenario_broadcast(tf::AtomicNotifier& ec, int round, int N) {
  std::atomic<int> pred{0}, prepared{0}, woke{0};

  std::vector<std::thread> ts;
  for (int i = 0; i < N; ++i) {
    ts.emplace_back([&, i]{
      ec.prepare_wait(static_cast<size_t>(i));
      if (pred.load(std::memory_order_seq_cst)) {   // cannot happen (handshake)
        ec.cancel_wait(static_cast<size_t>(i));
        woke.fetch_add(1, std::memory_order_release);
        return;
      }
      prepared.fetch_add(1, std::memory_order_seq_cst);   // window opens
      const int d = (round + i) & 3;
      if (d == 0) std::this_thread::sleep_for(std::chrono::microseconds(100));
      else        spin(d * 50);
      ec.commit_wait(static_cast<size_t>(i));
      woke.fetch_add(1, std::memory_order_release);
    });
  }

  if (!await(prepared, N, 3.0)) {
    for (auto& t : ts) t.detach();
    fail("waiters never reached prepare_wait");
  }
  pred.store(1, std::memory_order_seq_cst);
  ec.notify_all();

  join_or_fail(ec, woke, N, ts,
    "at least one waiter stayed blocked in commit_wait after notify_all was "
    "issued inside the prepare_wait/commit_wait window");

  check_idle(ec, "scenario_broadcast");
}

// ---------------------------------------------------------------------------
// Scenario 4: no notification at all -> commit_wait must block (it may only
// return once someone actually notifies).
// ---------------------------------------------------------------------------
static void scenario_no_notify(tf::AtomicNotifier& ec) {
  std::atomic<int> entered{0}, returned{0};

  std::vector<std::thread> ts;
  ts.emplace_back([&]{
    ec.prepare_wait(2);
    entered.store(1, std::memory_order_release);
    ec.commit_wait(2);
    returned.store(1, std::memory_order_release);
  });

  if (!await(entered, 1, 3.0)) {
    for (auto& t : ts) t.detach();
    fail("waiter never reached commit_wait");
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  if (returned.load(std::memory_order_acquire) != 0) {
    for (auto& t : ts) t.join();
    fail("commit_wait returned although no notification was ever issued");
  }
  ec.notify_all();
  join_or_fail(ec, returned, 1, ts,
    "commit_wait stayed blocked even after notify_all");

  check_idle(ec, "scenario_no_notify");
}

// ---------------------------------------------------------------------------
// Scenario 5: randomized producer/consumer stress; any wakeup lost in the
// prepare_wait/commit_wait window shows up as undrained work.
// ---------------------------------------------------------------------------
static void scenario_stress(tf::AtomicNotifier& ec) {
  const int C = 3;
  const int K = 800;
  std::atomic<int> work{0}, stop{0}, exited{0}, consumed{0};

  std::vector<std::thread> cs;
  for (int c = 0; c < C; ++c) {
    cs.emplace_back([&, c]{
      for (;;) {
        int w = work.load(std::memory_order_seq_cst);
        bool got = false;
        while (w > 0) {
          if (work.compare_exchange_weak(w, w - 1, std::memory_order_seq_cst)) {
            got = true;
            break;
          }
        }
        if (got) { consumed.fetch_add(1, std::memory_order_relaxed); continue; }
        if (stop.load(std::memory_order_seq_cst)) break;

        ec.prepare_wait(static_cast<size_t>(c));
        if (work.load(std::memory_order_seq_cst) > 0 ||
            stop.load(std::memory_order_seq_cst)) {
          ec.cancel_wait(static_cast<size_t>(c));
          continue;
        }
        ec.commit_wait(static_cast<size_t>(c));   // window is right above
      }
      exited.fetch_add(1, std::memory_order_release);
    });
  }

  for (int k = 0; k < K; ++k) {
    work.fetch_add(1, std::memory_order_seq_cst);
    ec.notify_one();
    if ((k & 63) == 0) std::this_thread::yield();
  }

  // all produced work must be drained
  auto t0 = clk::now();
  while (work.load(std::memory_order_seq_cst) != 0) {
    if (secs_since(t0) > 4.0) {
      stop.store(1, std::memory_order_seq_cst);
      rescue(ec, exited, C, 2.0);
      if (exited.load(std::memory_order_acquire) < C) { for (auto& t : cs) t.detach(); }
      else                                            { for (auto& t : cs) t.join(); }
      fail("work items stayed unconsumed while consumers slept: a notification "
           "was lost in the prepare_wait/commit_wait window");
    }
    std::this_thread::yield();
  }

  stop.store(1, std::memory_order_seq_cst);
  t0 = clk::now();
  while (exited.load(std::memory_order_acquire) < C) {
    ec.notify_all();
    if (secs_since(t0) > 3.0) {
      for (auto& t : cs) t.detach();
      fail("consumer never returned from commit_wait during shutdown");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  for (auto& t : cs) t.join();

  if (consumed.load(std::memory_order_relaxed) != K) {
    fail("token accounting mismatch after stress round");
  }
  check_idle(ec, "scenario_stress");
}

// ---------------------------------------------------------------------------

int main() {
  tf::AtomicNotifier ec(8);

  const auto start = clk::now();
  int round = 0;

  while (round < 400 && secs_since(start) < 12.0) {
    std::fprintf(stderr, "ROUND %d\n", round);

    scenario_window(ec, round);
    scenario_cancel(ec, round);
    scenario_broadcast(ec, round, 4);
    if (round % 10 == 0) scenario_no_notify(ec);
    if (round % 20 == 5) scenario_stress(ec);

    ++round;
  }

  check_idle(ec, "end of test");
  std::fprintf(stderr, "no bug found after %d rounds\n", round);
  return 0;
}

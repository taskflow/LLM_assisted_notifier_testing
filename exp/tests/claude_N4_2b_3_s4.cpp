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

static clk::time_point g_start;

// wait until flag >= target, bounded by ms milliseconds; false on timeout
static bool wait_until_ge(const std::atomic<int>& f, int target, int ms) {
  auto dl = clk::now() + std::chrono::milliseconds(ms);
  while(f.load(std::memory_order_acquire) < target) {
    if(clk::now() >= dl) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

static void spin_delay(unsigned n) {
  if((n & 7u) == 0u) {
    std::this_thread::yield();
  }
  volatile unsigned x = 0;
  for(unsigned i=0; i<n; ++i) {
    x = x + 1u;
  }
  (void)x;
}

static inline uint64_t next_rand(uint64_t& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17;
  return s;
}

enum class Kind { One, All, N };

static void do_notify(tf::NonblockingNotifier& n, Kind k, size_t cnt) {
  switch(k) {
    case Kind::One: n.notify_one();  break;
    case Kind::All: n.notify_all();  break;
    case Kind::N:   n.notify_n(cnt); break;
  }
}

// ---------------------------------------------------------------------------
// Scenario 1: deterministic notification strictly inside the
//             prepare_wait -> commit_wait window.
//
//   waiter:    prepare_wait(0)
//              recheck predicate  (still false: notifier is held back)
//              ---- window opens ----
//              (blocked until the notifier says it has notified)
//              commit_wait(0)                <-- must return, not hang
//
//   notifier:  (waits for the window)
//              predicate = true
//              notify_xxx()
//
// This is a legal execution of the documented protocol: the waiter read the
// predicate *before* the notifier stored it, so it is entitled to proceed to
// commit_wait. commit_wait must observe that it has already been notified
// and return.
// ---------------------------------------------------------------------------
static void scenario_notify_in_window(Kind k) {

  tf::NonblockingNotifier notifier(4);

  std::atomic<int> predicate{0}, phase{0}, notified{0}, done{0};

  std::thread w([&]{
    notifier.prepare_wait(0);
    if(predicate.load(std::memory_order_seq_cst)) {
      // cannot happen with this handshake, but honour the protocol anyway
      notifier.cancel_wait(0);
      done.store(1, std::memory_order_release);
      return;
    }
    phase.store(1, std::memory_order_release);   // open the window

    // stay inside the window until the notification has been issued
    auto dl = clk::now() + std::chrono::milliseconds(5000);
    while(notified.load(std::memory_order_acquire) == 0 && clk::now() < dl) {
      std::this_thread::yield();
    }
    notifier.commit_wait(0);                     // must not block forever
    done.store(1, std::memory_order_release);
  });

  if(!wait_until_ge(phase, 1, 10000)) {
    fail("waiter never entered the prepare_wait/commit_wait window");
  }

  predicate.store(1, std::memory_order_seq_cst);
  do_notify(notifier, k, 2);
  notified.store(1, std::memory_order_release);

  if(!wait_until_ge(done, 1, 3000)) {
    fail("commit_wait never returned although the notification was issued "
         "between prepare_wait and commit_wait (lost wakeup / infinite spin)");
  }
  w.join();
}

// ---------------------------------------------------------------------------
// Scenario 2: same window, but the notification is raced against
//             commit_wait with randomized delays on both sides, so it may
//             land before the commit CAS (pre-waiter consumed) or after it
//             (parked waiter must be unparked). Both must terminate.
// ---------------------------------------------------------------------------
static void scenario_random_race(Kind k, uint64_t& rng) {

  tf::NonblockingNotifier notifier(4);

  std::atomic<int> predicate{0}, phase{0}, done{0};

  unsigned d1 = static_cast<unsigned>(next_rand(rng) % 500u);
  unsigned d2 = static_cast<unsigned>(next_rand(rng) % 500u);

  std::thread w([&]{
    notifier.prepare_wait(0);
    if(predicate.load(std::memory_order_seq_cst)) {
      notifier.cancel_wait(0);
      done.store(1, std::memory_order_release);
      return;
    }
    phase.store(1, std::memory_order_release);   // window open
    spin_delay(d1);
    notifier.commit_wait(0);
    done.store(1, std::memory_order_release);
  });

  if(!wait_until_ge(phase, 1, 10000)) {
    fail("waiter never entered the prepare_wait/commit_wait window");
  }

  spin_delay(d2);
  predicate.store(1, std::memory_order_seq_cst);
  do_notify(notifier, k, 2);

  if(!wait_until_ge(done, 1, 3000)) {
    fail("waiter never woke up from a notification racing the "
         "prepare_wait -> commit_wait transition");
  }
  w.join();
}

// ---------------------------------------------------------------------------
// Scenario 3: several waiters all sitting in the window, one bulk
//             notification consuming all pre-waiters. Every waiter must
//             leave commit_wait.
// ---------------------------------------------------------------------------
static void scenario_multi(Kind k, size_t nw) {

  tf::NonblockingNotifier notifier(nw + 1);

  std::atomic<int> predicate{0}, arrived{0}, go{0}, done{0};

  std::vector<std::thread> ts;
  ts.reserve(nw);

  for(size_t i=0; i<nw; ++i) {
    ts.emplace_back([&, i]{
      notifier.prepare_wait(i);
      if(predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(i);
        done.fetch_add(1, std::memory_order_release);
        return;
      }
      arrived.fetch_add(1, std::memory_order_release);   // in the window

      auto dl = clk::now() + std::chrono::milliseconds(5000);
      while(go.load(std::memory_order_acquire) == 0 && clk::now() < dl) {
        std::this_thread::yield();
      }
      notifier.commit_wait(i);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  if(!wait_until_ge(arrived, static_cast<int>(nw), 10000)) {
    fail("not all waiters reached the prepare_wait/commit_wait window");
  }

  predicate.store(1, std::memory_order_seq_cst);
  if(k == Kind::All) {
    notifier.notify_all();
  }
  else {
    notifier.notify_n(nw);   // nw < size(), so all pre-waiters are released
  }
  go.store(1, std::memory_order_release);

  if(!wait_until_ge(done, static_cast<int>(nw), 3000)) {
    fail("at least one commit_wait hung although its pre-wait ticket was "
         "consumed by a notification inside the window");
  }
  for(auto& t : ts) {
    t.join();
  }
}

// ---------------------------------------------------------------------------
// Scenario 4: the cancel side of the same window (sanity / coverage):
//             notification lands in the window, waiter then rechecks and
//             cancels. cancel_wait must return promptly.
// ---------------------------------------------------------------------------
static void scenario_cancel_in_window(Kind k) {

  tf::NonblockingNotifier notifier(4);

  std::atomic<int> phase{0}, notified{0}, done{0};

  std::thread w([&]{
    notifier.prepare_wait(0);
    phase.store(1, std::memory_order_release);
    auto dl = clk::now() + std::chrono::milliseconds(5000);
    while(notified.load(std::memory_order_acquire) == 0 && clk::now() < dl) {
      std::this_thread::yield();
    }
    notifier.cancel_wait(0);
    done.store(1, std::memory_order_release);
  });

  if(!wait_until_ge(phase, 1, 10000)) {
    fail("waiter never entered the prepare_wait window (cancel variant)");
  }
  do_notify(notifier, k, 2);
  notified.store(1, std::memory_order_release);

  if(!wait_until_ge(done, 1, 3000)) {
    fail("cancel_wait hung after a notification inside the "
         "prepare_wait window");
  }
  w.join();
}

// ---------------------------------------------------------------------------
int main() {

  g_start = clk::now();

  uint64_t rng = 0x9E3779B97F4A7C15ull;

  const int MAX_ROUNDS = 4000;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    scenario_notify_in_window(Kind::One);
    scenario_notify_in_window(Kind::All);
    scenario_notify_in_window(Kind::N);

    scenario_random_race(Kind::One, rng);
    scenario_random_race(Kind::All, rng);
    scenario_random_race(Kind::N,   rng);

    scenario_multi(Kind::All, 3);
    scenario_multi(Kind::N,   3);

    scenario_cancel_in_window(Kind::One);

    if(clk::now() - g_start > std::chrono::seconds(12)) {
      break;
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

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

using clk = std::chrono::steady_clock;

static inline void spin_pause(unsigned n) {
  volatile unsigned x = 0;
  for(unsigned i = 0; i < n; ++i) { x = x + 1u; }
}

static inline uint32_t xorshift(uint32_t& s) {
  s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s;
}

// bounded wait for a flag; returns false on timeout
static bool wait_flag(const std::atomic<bool>& f, int ms) {
  if(f.load(std::memory_order_acquire)) return true;
  for(int i = 0; i < 4000; ++i) {
    if(f.load(std::memory_order_acquire)) return true;
    spin_pause(40);
  }
  auto dl = clk::now() + std::chrono::milliseconds(ms);
  while(clk::now() < dl) {
    if(f.load(std::memory_order_acquire)) return true;
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  return f.load(std::memory_order_acquire);
}

// bounded wait for an int counter to reach a value; returns false on timeout
static bool wait_count(const std::atomic<int>& c, int target, int ms) {
  auto dl = clk::now() + std::chrono::milliseconds(ms);
  for(int i = 0; i < 4000; ++i) {
    if(c.load(std::memory_order_acquire) >= target) return true;
    spin_pause(40);
  }
  while(clk::now() < dl) {
    if(c.load(std::memory_order_acquire) >= target) return true;
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  return c.load(std::memory_order_acquire) >= target;
}

static const int TIMEOUT_MS = 2000;   // generous; a correct impl returns at once

// ---------------------------------------------------------------------------
// Test A: one waiter. The notifier is released only once the waiter has passed
// prepare_wait AND its predicate check, i.e. it fires strictly inside the
// prepare_wait -> commit_wait window (possibly while the thread already sleeps
// inside commit_wait, depending on the randomized delays).
// ---------------------------------------------------------------------------
static void test_window_single(uint32_t seed, bool use_notify_all) {

  tf::AtomicNotifier ec(1);

  std::atomic<bool> pred{false};
  std::atomic<int>  phase{0};        // 0 = not yet, 1 = inside window, 2 = cancelled
  std::atomic<bool> done{false};

  const unsigned dw = seed        % 96;   // waiter delay inside the window
  const unsigned dn = (seed >> 9) % 96;   // notifier delay after the handshake

  std::thread waiter([&]{
    // protocol step 1: fast path
    if(pred.load(std::memory_order_seq_cst)) {
      phase.store(2, std::memory_order_release);
      done.store(true, std::memory_order_release);
      return;
    }
    // protocol step 2
    ec.prepare_wait(0);
    if(pred.load(std::memory_order_seq_cst)) {   // predicate re-check
      ec.cancel_wait(0);
      phase.store(2, std::memory_order_release);
      done.store(true, std::memory_order_release);
      return;
    }
    // ---- we are now provably inside the window ----
    phase.store(1, std::memory_order_release);
    spin_pause(dw);
    ec.commit_wait(0);                            // must not block forever
    done.store(true, std::memory_order_release);
  });

  std::thread notifier([&]{
    auto dl = clk::now() + std::chrono::milliseconds(TIMEOUT_MS);
    while(phase.load(std::memory_order_acquire) == 0 && clk::now() < dl) {
      spin_pause(8);
    }
    if(phase.load(std::memory_order_acquire) != 1) return;  // cancelled / timed out
    spin_pause(dn);
    pred.store(true, std::memory_order_seq_cst);
    if(use_notify_all) ec.notify_all(); else ec.notify_one();
  });

  if(!wait_flag(done, TIMEOUT_MS)) {
    fail("single waiter never returned from commit_wait although the notify was "
         "issued inside the prepare_wait/commit_wait window (lost wakeup)");
  }

  waiter.join();
  notifier.join();

  if(ec.num_waiters() != 0) {
    fail("waiter count is not zero after the wait completed (leaked/underflowed "
         "waiter count around the prepare_wait/commit_wait window)");
  }
}

// ---------------------------------------------------------------------------
// Test B: two waiters both parked in the window, single notify_all must wake
// both of them.
// ---------------------------------------------------------------------------
static void test_window_broadcast(uint32_t seed) {

  tf::AtomicNotifier ec(2);

  std::atomic<bool> pred{false};
  std::atomic<int>  ready{0};
  std::atomic<bool> done0{false}, done1{false};

  const unsigned d0 = seed         % 96;
  const unsigned d1 = (seed >> 7)  % 96;
  const unsigned dn = (seed >> 15) % 96;

  auto body = [&](size_t idx, unsigned delay, std::atomic<bool>& done) {
    if(pred.load(std::memory_order_seq_cst)) {
      ready.fetch_add(1, std::memory_order_release);
      done.store(true, std::memory_order_release);
      return;
    }
    ec.prepare_wait(idx);
    if(pred.load(std::memory_order_seq_cst)) {
      ec.cancel_wait(idx);
      ready.fetch_add(1, std::memory_order_release);
      done.store(true, std::memory_order_release);
      return;
    }
    ready.fetch_add(1, std::memory_order_release);
    spin_pause(delay);
    ec.commit_wait(idx);
    done.store(true, std::memory_order_release);
  };

  std::thread w0([&]{ body(0, d0, done0); });
  std::thread w1([&]{ body(1, d1, done1); });

  std::thread notifier([&]{
    if(!wait_count(ready, 2, TIMEOUT_MS)) return;
    spin_pause(dn);
    pred.store(true, std::memory_order_seq_cst);
    ec.notify_all();
  });

  bool ok0 = wait_flag(done0, TIMEOUT_MS);
  bool ok1 = wait_flag(done1, TIMEOUT_MS);
  if(!ok0 || !ok1) {
    fail("notify_all issued inside the prepare_wait/commit_wait window failed to "
         "release every parked waiter (lost broadcast wakeup)");
  }

  w0.join();
  w1.join();
  notifier.join();

  if(ec.num_waiters() != 0) {
    fail("waiter count is not zero after both broadcast waiters completed");
  }
}

// ---------------------------------------------------------------------------
// Test C: unsynchronized race. The notify may land before prepare_wait, in the
// window, or during commit_wait. The Dekker-style protocol guarantees the
// waiter either observes the predicate (and cancels) or observes the epoch
// bump; it must never block indefinitely.
// ---------------------------------------------------------------------------
static void test_free_race(uint32_t seed) {

  tf::AtomicNotifier ec(1);

  std::atomic<bool> pred{false};
  std::atomic<bool> done{false};
  std::atomic<bool> go{false};

  const unsigned dw = seed        % 160;
  const unsigned dn = (seed >> 6) % 160;

  std::thread waiter([&]{
    while(!go.load(std::memory_order_acquire)) spin_pause(4);
    spin_pause(dw);
    if(pred.load(std::memory_order_seq_cst)) {
      done.store(true, std::memory_order_release);
      return;
    }
    ec.prepare_wait(0);
    if(pred.load(std::memory_order_seq_cst)) {
      ec.cancel_wait(0);
      done.store(true, std::memory_order_release);
      return;
    }
    ec.commit_wait(0);
    done.store(true, std::memory_order_release);
  });

  std::thread notifier([&]{
    while(!go.load(std::memory_order_acquire)) spin_pause(4);
    spin_pause(dn);
    pred.store(true, std::memory_order_seq_cst);
    ec.notify_all();
  });

  go.store(true, std::memory_order_release);

  if(!wait_flag(done, TIMEOUT_MS)) {
    fail("waiter blocked forever in the racing prepare_wait/notify sequence: "
         "neither the predicate nor the epoch change was observed");
  }

  waiter.join();
  notifier.join();

  if(ec.num_waiters() != 0) {
    fail("waiter count is not zero after the racing wait completed");
  }
}

// ---------------------------------------------------------------------------

int main() {

  const int  MAX_ROUNDS = 3000;
  const auto deadline   = clk::now() + std::chrono::seconds(18);

  uint32_t seed = 0x9e3779b9u;

  for(int r = 0; r < MAX_ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    if(clk::now() >= deadline) break;

    uint32_t s = xorshift(seed) ^ (uint32_t)(r * 2654435761u);

    test_window_single(s, false);                 // window + notify_one
    test_window_single(xorshift(seed), true);     // window + notify_all
    test_window_broadcast(xorshift(seed));        // window + broadcast
    test_free_race(xorshift(seed));               // unsynchronized race
  }

  return 0;
}

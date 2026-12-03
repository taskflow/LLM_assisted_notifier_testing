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

static void spin_pause(unsigned n) {
  volatile unsigned x = 0;
  for(unsigned i = 0; i < n; ++i) { x = x + 1; }
  (void)x;
}

static uint32_t rng_next(uint32_t& s) {
  s ^= s << 13; s ^= s >> 17; s ^= s << 5;
  return s;
}

static void wait_start(std::atomic<int>& s) {
  int k = 0;
  while(s.load(std::memory_order_acquire) == 0) {
    if(++k > 20000) { std::this_thread::yield(); k = 0; }
  }
}

// bounded wait so that a lost wakeup is reported as a failure, not a hang
template <typename P>
static bool wait_until_true(P pred, int ms) {
  auto deadline = clk::now() + std::chrono::milliseconds(ms);
  int k = 0;
  while(!pred()) {
    if(++k >= 256) {
      k = 0;
      if(clk::now() > deadline) return false;
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

static const int TIMEOUT_MS = 4000;

// ---------------------------------------------------------------------------
// 1) deterministic: notify_one() lands strictly inside the
//    prepare_wait -> commit_wait window of a single waiter
// ---------------------------------------------------------------------------
static void test_window_single() {

  tf::AtomicNotifier* ec = new tf::AtomicNotifier(1);

  std::atomic<bool> pred{false};
  std::atomic<int>  stage{0};   // 0: start, 1: waiter inside window,
                                // 2: notify issued, 3: waiter done

  std::thread t([&]{
    if(pred.load(std::memory_order_acquire)) {
      stage.store(3, std::memory_order_release);
      return;
    }
    ec->prepare_wait(0);
    if(pred.load(std::memory_order_acquire)) {          // predicate re-check
      ec->cancel_wait(0);
      stage.store(3, std::memory_order_release);
      return;
    }
    // ---- we are now exactly in the window ----
    stage.store(1, std::memory_order_release);
    while(stage.load(std::memory_order_acquire) < 2) {
      std::this_thread::yield();
    }
    ec->commit_wait(0);                                  // must not block
    stage.store(3, std::memory_order_release);
  });

  if(!wait_until_true([&]{ return stage.load(std::memory_order_acquire) >= 1; },
                      TIMEOUT_MS)) {
    fail("waiter never reached the prepare_wait/commit_wait window");
  }
  if(stage.load(std::memory_order_acquire) == 3) {
    fail("waiter left the two-phase protocol although the predicate was false");
  }
  if(ec->num_waiters() == 0) {
    fail("prepare_wait did not register the waiter in _state");
  }

  pred.store(true, std::memory_order_release);
  ec->notify_one();                    // <-- notification inside the window
  stage.store(2, std::memory_order_release);

  if(!wait_until_true([&]{ return stage.load(std::memory_order_acquire) == 3; },
                      TIMEOUT_MS)) {
    fail("lost wakeup: commit_wait blocked forever although notify_one() was "
         "issued between prepare_wait and commit_wait");
  }
  t.join();

  if(ec->num_waiters() != 0) {
    fail("waiter count in _state not restored to zero after commit_wait");
  }
  delete ec;
}

// ---------------------------------------------------------------------------
// 2) deterministic: several waiters all sitting in the window, woken by
//    notify_all() / notify_n(N)
// ---------------------------------------------------------------------------
static void test_window_multi(size_t N, int mode) {

  tf::AtomicNotifier* ec = new tf::AtomicNotifier(N);

  std::atomic<bool>   pred{false};
  std::atomic<size_t> in_window{0};
  std::atomic<size_t> finished{0};
  std::atomic<int>    go{0};

  std::vector<std::thread> ts;
  ts.reserve(N);
  for(size_t i = 0; i < N; ++i) {
    ts.emplace_back([&, i]{
      ec->prepare_wait(i);
      if(pred.load(std::memory_order_acquire)) {
        ec->cancel_wait(i);
        finished.fetch_add(1, std::memory_order_release);
        return;
      }
      in_window.fetch_add(1, std::memory_order_release);
      while(go.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
      }
      ec->commit_wait(i);
      finished.fetch_add(1, std::memory_order_release);
    });
  }

  if(!wait_until_true([&]{ return in_window.load(std::memory_order_acquire) == N; },
                      TIMEOUT_MS)) {
    fail("not all waiters reached the prepare_wait/commit_wait window");
  }
  if(ec->num_waiters() == 0) {
    fail("prepare_wait did not register any waiter in _state");
  }

  pred.store(true, std::memory_order_release);
  if(mode == 0) ec->notify_all();      // <-- notification inside the window
  else          ec->notify_n(N);
  go.store(1, std::memory_order_release);

  if(!wait_until_true([&]{ return finished.load(std::memory_order_acquire) == N; },
                      TIMEOUT_MS)) {
    fail("lost wakeup: some waiter stayed blocked in commit_wait although a "
         "broadcast notification was issued inside the window");
  }
  for(auto& t : ts) t.join();

  if(ec->num_waiters() != 0) {
    fail("waiter count in _state not restored to zero after commit_wait (multi)");
  }
  delete ec;
}

// ---------------------------------------------------------------------------
// 3) randomized race around the window
// ---------------------------------------------------------------------------
static void test_race(uint32_t& seed) {

  tf::AtomicNotifier* ec = new tf::AtomicNotifier(1);

  std::atomic<bool> pred{false};
  std::atomic<int>  start{0};
  std::atomic<int>  done{0};

  unsigned s1 = rng_next(seed) % 96;   // before prepare_wait
  unsigned s2 = rng_next(seed) % 96;   // inside the window
  unsigned s3 = rng_next(seed) % 96;   // before the notification

  std::thread w([&]{
    wait_start(start);
    spin_pause(s1);
    if(!pred.load(std::memory_order_acquire)) {
      ec->prepare_wait(0);
      if(pred.load(std::memory_order_acquire)) {
        ec->cancel_wait(0);
      }
      else {
        spin_pause(s2);                // <-- the targeted window
        ec->commit_wait(0);
      }
    }
    done.store(1, std::memory_order_release);
  });

  std::thread n([&]{
    wait_start(start);
    spin_pause(s3);
    pred.store(true, std::memory_order_release);
    ec->notify_one();
  });

  start.store(1, std::memory_order_release);
  n.join();

  if(!wait_until_true([&]{ return done.load(std::memory_order_acquire) == 1; },
                      TIMEOUT_MS)) {
    fail("lost wakeup: waiter stuck in commit_wait after a concurrent "
         "notify_one() racing with the prepare_wait/commit_wait window");
  }
  w.join();

  if(ec->num_waiters() != 0) {
    fail("waiter count in _state corrupted after racy notify_one()");
  }
  delete ec;
}

// ---------------------------------------------------------------------------
// 4) sanity: without a notification commit_wait must block
// ---------------------------------------------------------------------------
static void test_blocks_without_notify() {

  tf::AtomicNotifier* ec = new tf::AtomicNotifier(1);

  std::atomic<bool> pred{false};
  std::atomic<int>  done{0};

  std::thread t([&]{
    ec->prepare_wait(0);
    if(pred.load(std::memory_order_acquire)) ec->cancel_wait(0);
    else                                     ec->commit_wait(0);
    done.store(1, std::memory_order_release);
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  if(done.load(std::memory_order_acquire) == 1) {
    fail("commit_wait returned although no notification was ever issued");
  }

  pred.store(true, std::memory_order_release);
  ec->notify_all();

  if(!wait_until_true([&]{ return done.load(std::memory_order_acquire) == 1; },
                      TIMEOUT_MS)) {
    fail("waiter blocked in commit_wait was not released by notify_all()");
  }
  t.join();

  if(ec->num_waiters() != 0) {
    fail("waiter count in _state not restored to zero after a blocking wait");
  }
  delete ec;
}

// ---------------------------------------------------------------------------

int main() {

  const auto t0 = clk::now();
  const int  MAX_ROUNDS = 500;

  uint32_t seed = 0x9e3779b9u;

  for(int r = 0; r < MAX_ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    test_window_single();
    test_window_multi(4, r & 1);

    for(int k = 0; k < 4; ++k) {
      test_race(seed);
    }

    if(r < 3) {
      test_blocks_without_notify();
    }

    if(clk::now() - t0 > std::chrono::seconds(18)) {
      break;
    }
  }

  return 0;
}

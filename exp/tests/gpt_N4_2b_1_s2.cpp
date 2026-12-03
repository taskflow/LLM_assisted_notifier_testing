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

static constexpr int WAITER_COUNT = 32;
static constexpr int MAX_ROUNDS = 500;

using Clock = std::chrono::steady_clock;

struct Shared {
  explicit Shared(size_t n) : notifier(n) {}

  tf::NonblockingNotifier notifier;
  std::atomic<int> round{-1};
  std::atomic<int> allowed_id{-1};
  std::atomic<int> ready{0};
  std::atomic<int> woke{0};
};

static void spin_once() {
  std::this_thread::yield();
}

static void wait_for_ready(Shared& s) {
  const auto deadline = Clock::now() + std::chrono::seconds(5);
  while(s.ready.load(std::memory_order_acquire) != WAITER_COUNT) {
    if(Clock::now() > deadline) {
      fail("worker startup timeout");
    }
    spin_once();
  }
}

static void wait_for_committed_count(Shared& s, size_t expected) {
  const auto deadline = Clock::now() + std::chrono::seconds(5);

  while(true) {
    const size_t n = s.notifier.num_waiters();

    if(n > expected) {
      fail("more waiters committed than expected");
    }

    if(n == expected) {
      return;
    }

    if(Clock::now() > deadline) {
      fail("timeout waiting for waiters to reach committed state");
    }

    spin_once();
  }
}

static void wait_for_wake_result(
  Shared& s,
  int expected_woke,
  size_t expected_waiters,
  const char* timeout_reason
) {
  const auto deadline = Clock::now() + std::chrono::seconds(5);

  while(true) {
    const int w = s.woke.load(std::memory_order_acquire);
    const size_t n = s.notifier.num_waiters();

    if(w > expected_woke) {
      fail("too many threads woke after notify");
    }

    if(n < expected_waiters) {
      fail("too many waiters were released by notify");
    }

    if(w == expected_woke && n == expected_waiters) {
      return;
    }

    if(Clock::now() > deadline) {
      fail(timeout_reason);
    }

    spin_once();
  }
}

static void require_stable_result(
  Shared& s,
  int expected_woke,
  size_t expected_waiters
) {
  const auto deadline = Clock::now() + std::chrono::milliseconds(2);

  while(Clock::now() < deadline) {
    const int w = s.woke.load(std::memory_order_acquire);
    const size_t n = s.notifier.num_waiters();

    if(w != expected_woke || n != expected_waiters) {
      fail("wake result was not exactly stable");
    }

    spin_once();
  }
}

static void worker(Shared& s, int id) {
  s.ready.fetch_add(1, std::memory_order_release);

  int last_round = -1;

  while(true) {
    int r = s.round.load(std::memory_order_acquire);

    while(r < 0 || r == last_round) {
      if(r == -2) {
        return;
      }
      spin_once();
      r = s.round.load(std::memory_order_acquire);
    }

    last_round = r;

    while(s.allowed_id.load(std::memory_order_acquire) != id) {
      if(s.round.load(std::memory_order_acquire) == -2) {
        return;
      }
      spin_once();
    }

    s.notifier.prepare_wait(static_cast<size_t>(id));
    s.notifier.commit_wait(static_cast<size_t>(id));

    const int now_woke = s.woke.fetch_add(1, std::memory_order_acq_rel) + 1;
    if(now_woke > WAITER_COUNT) {
      fail("wake counter exceeded waiter count");
    }

    while(s.round.load(std::memory_order_acquire) == r) {
      spin_once();
    }
  }
}

static int run_round(Shared& s, int r) {
  std::fprintf(stderr, "ROUND %d\n", r);
  std::fflush(stderr);

  if(s.notifier.num_waiters() != 0) {
    fail("waiters remained before starting next round");
  }

  s.woke.store(0, std::memory_order_release);
  s.allowed_id.store(-1, std::memory_order_release);
  s.round.store(r, std::memory_order_release);

  // Force every thread into the committed waiter state before notifying.
  // The waiters are admitted one at a time so this test does not depend on
  // pre-wait ticket scheduling; notification starts only after num_waiters()
  // reports that all threads are parked as committed waiters.
  for(int id = 0; id < WAITER_COUNT; ++id) {
    s.allowed_id.store(id, std::memory_order_release);
    wait_for_committed_count(s, static_cast<size_t>(id + 1));
  }

  if(s.notifier.num_waiters() != static_cast<size_t>(WAITER_COUNT)) {
    fail("not all threads were committed before notify");
  }

  int expected_initial_wakes = 0;

  switch(r % 10) {
    case 0:
      expected_initial_wakes = 1;
      s.notifier.notify_one();
      break;

    case 1:
      expected_initial_wakes = 1;
      s.notifier.notify_n(1);
      break;

    case 2:
      expected_initial_wakes = 2;
      s.notifier.notify_n(2);
      break;

    case 3:
      expected_initial_wakes = 3;
      s.notifier.notify_n(3);
      break;

    case 4:
      expected_initial_wakes = WAITER_COUNT / 2;
      s.notifier.notify_n(static_cast<size_t>(expected_initial_wakes));
      break;

    case 5:
      expected_initial_wakes = WAITER_COUNT - 1;
      s.notifier.notify_n(static_cast<size_t>(expected_initial_wakes));
      break;

    case 6:
      expected_initial_wakes = WAITER_COUNT;
      s.notifier.notify_all();
      break;

    case 7:
      expected_initial_wakes = 4;
      for(int i = 0; i < expected_initial_wakes; ++i) {
        s.notifier.notify_one();
      }
      break;

    case 8:
      expected_initial_wakes = 0;
      s.notifier.notify_n(0);
      break;

    case 9:
      expected_initial_wakes = WAITER_COUNT;
      s.notifier.notify_n(static_cast<size_t>(WAITER_COUNT));
      break;
  }

  const size_t expected_remaining =
    static_cast<size_t>(WAITER_COUNT - expected_initial_wakes);

  wait_for_wake_result(
    s,
    expected_initial_wakes,
    expected_remaining,
    "timeout waiting for exactly the expected initial wakeups"
  );

  require_stable_result(s, expected_initial_wakes, expected_remaining);

  if(expected_initial_wakes < WAITER_COUNT) {
    s.notifier.notify_all();

    wait_for_wake_result(
      s,
      WAITER_COUNT,
      0,
      "cleanup notify_all did not wake all remaining waiters"
    );

    require_stable_result(s, WAITER_COUNT, 0);
  }

  if(s.notifier.num_waiters() != 0) {
    fail("waiters remained after all threads woke");
  }

  return 0;
}

int main() {
  Shared s(WAITER_COUNT);

  std::vector<std::thread> threads;
  threads.reserve(WAITER_COUNT);

  for(int i = 0; i < WAITER_COUNT; ++i) {
    threads.emplace_back(worker, std::ref(s), i);
  }

  wait_for_ready(s);

  const auto global_deadline = Clock::now() + std::chrono::seconds(22);

  int r = 0;
  for(; r < MAX_ROUNDS; ++r) {
    if(Clock::now() > global_deadline) {
      break;
    }
    run_round(s, r);
  }

  s.allowed_id.store(-1, std::memory_order_release);
  s.round.store(-2, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  if(s.notifier.num_waiters() != 0) {
    fail("waiters remained at shutdown");
  }

  return 0;
}

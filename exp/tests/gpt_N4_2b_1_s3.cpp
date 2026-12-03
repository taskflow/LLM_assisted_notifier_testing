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

namespace {

using Clock = std::chrono::steady_clock;

constexpr int NUM_WAITERS = 16;
constexpr int MAX_ROUNDS = 1000;
constexpr auto PHASE_TIMEOUT = std::chrono::seconds(5);

void wait_for_wake_count(std::atomic<int>& woke, int expected, const char* timeout_reason) {
  const auto deadline = Clock::now() + PHASE_TIMEOUT;

  for (;;) {
    const int n = woke.load(std::memory_order_seq_cst);

    if (n > expected) {
      fail("too many threads woke");
    }

    if (n == expected) {
      return;
    }

    if (Clock::now() >= deadline) {
      fail(timeout_reason);
    }

    std::this_thread::yield();
  }
}

void check_count_stays_exact(std::atomic<int>& woke, int expected) {
  const auto until = Clock::now() + std::chrono::milliseconds(5);

  while (Clock::now() < until) {
    const int n = woke.load(std::memory_order_seq_cst);
    if (n != expected) {
      fail("wake count was not exactly the expected value");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

void run_round(int round) {
  tf::NonblockingNotifier notifier(NUM_WAITERS);

  std::atomic<int> turn {-1};
  std::atomic<int> woke {0};

  std::vector<std::thread> threads;
  threads.reserve(NUM_WAITERS);

  for (int i = 0; i < NUM_WAITERS; ++i) {
    threads.emplace_back([&, i] {
      while (turn.load(std::memory_order_acquire) != i) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(static_cast<size_t>(i));
      notifier.commit_wait(static_cast<size_t>(i));

      const int old = woke.fetch_add(1, std::memory_order_seq_cst);
      if (old < 0 || old >= NUM_WAITERS) {
        fail("invalid wake count");
      }
    });
  }

  // Release waiters one at a time.  The main thread does not release waiter i+1
  // until waiter i is observably committed and parked.  This makes the test
  // deterministic with respect to the required "all waiters committed before
  // notify" condition.
  turn.store(0, std::memory_order_release);

  for (int i = 0; i < NUM_WAITERS; ++i) {
    const auto deadline = Clock::now() + PHASE_TIMEOUT;

    for (;;) {
      if (woke.load(std::memory_order_seq_cst) != 0) {
        fail("a waiter returned before notification");
      }

      const size_t n = notifier.num_waiters();

      if (n > static_cast<size_t>(i + 1)) {
        fail("too many committed waiters");
      }

      if (n == static_cast<size_t>(i + 1)) {
        break;
      }

      if (Clock::now() >= deadline) {
        fail("timeout waiting for all threads to enter committed waiter state");
      }

      std::this_thread::yield();
    }

    if (i + 1 < NUM_WAITERS) {
      turn.store(i + 1, std::memory_order_release);
    }
  }

  if (notifier.num_waiters() != static_cast<size_t>(NUM_WAITERS)) {
    fail("not all threads are in the committed waiter state before notify");
  }

  int expected = 0;

  switch (round % 3) {
    case 0:
      expected = 1;
      notifier.notify_one();
      break;

    case 1: {
      const int n = 1 + ((round * 7) % (NUM_WAITERS - 1));
      expected = n;
      notifier.notify_n(static_cast<size_t>(n));
      break;
    }

    default:
      expected = NUM_WAITERS;
      notifier.notify_all();
      break;
  }

  wait_for_wake_count(woke, expected, "timeout waiting for expected number of wakeups");
  check_count_stays_exact(woke, expected);

  const size_t remaining = notifier.num_waiters();
  if (remaining != static_cast<size_t>(NUM_WAITERS - expected)) {
    fail("committed waiter count after notification is incorrect");
  }

  if (expected < NUM_WAITERS) {
    notifier.notify_all();
    wait_for_wake_count(woke, NUM_WAITERS, "timeout during cleanup notify_all");
  }

  if (notifier.num_waiters() != 0) {
    fail("waiters remain after cleanup");
  }

  for (auto& t : threads) {
    t.join();
  }

  if (woke.load(std::memory_order_seq_cst) != NUM_WAITERS) {
    fail("final wake count is incorrect");
  }
}

}  // namespace

int main() {
  const auto stop = Clock::now() + std::chrono::seconds(18);

  for (int round = 0; round < MAX_ROUNDS; ++round) {
    if (Clock::now() >= stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    run_round(round);
  }

  return 0;
}

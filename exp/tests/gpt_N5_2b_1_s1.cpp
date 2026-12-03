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

constexpr int NWAITERS = 32;
constexpr int MAX_ROUNDS = 300;
constexpr auto TEST_BUDGET = std::chrono::seconds(18);
constexpr auto CASE_TIMEOUT = std::chrono::seconds(4);

inline bool timed_out(std::chrono::steady_clock::time_point deadline) {
  return std::chrono::steady_clock::now() >= deadline;
}

void spin_pause() {
  std::this_thread::yield();
}

void run_case(int mode) {
  tf::NonblockingNotifier notifier(NWAITERS);

  std::atomic<int> started {0};
  std::atomic<int> woke {0};
  std::atomic<bool> go {false};

  std::vector<std::thread> threads;
  threads.reserve(NWAITERS);

  for(int i=0; i<NWAITERS; ++i) {
    threads.emplace_back([&, i] {
      started.fetch_add(1, std::memory_order_release);

      while(!go.load(std::memory_order_acquire)) {
        spin_pause();
      }

      notifier.prepare_wait(static_cast<size_t>(i));
      notifier.commit_wait(static_cast<size_t>(i));

      int n = woke.fetch_add(1, std::memory_order_acq_rel) + 1;
      if(n > NWAITERS) {
        fail("more wakeups than worker threads");
      }
    });
  }

  auto deadline = std::chrono::steady_clock::now() + CASE_TIMEOUT;

  while(started.load(std::memory_order_acquire) != NWAITERS) {
    if(timed_out(deadline)) {
      fail("timeout while starting worker threads");
    }
    spin_pause();
  }

  go.store(true, std::memory_order_release);

  deadline = std::chrono::steady_clock::now() + CASE_TIMEOUT;

  while(true) {
    if(woke.load(std::memory_order_acquire) != 0) {
      fail("waiter returned before any notification");
    }

    if(notifier.num_waiters() == static_cast<size_t>(NWAITERS)) {
      break;
    }

    if(timed_out(deadline)) {
      fail("timeout waiting for all threads to enter committed waiter state");
    }

    spin_pause();
  }

  if(woke.load(std::memory_order_acquire) != 0) {
    fail("waiter returned before notification after commit barrier");
  }

  int expected_first = 0;

  if(mode == 0) {
    expected_first = 1;
    notifier.notify_one();
  }
  else if(mode == 1) {
    expected_first = NWAITERS / 2;
    notifier.notify_n(static_cast<size_t>(expected_first));
  }
  else {
    expected_first = NWAITERS;
    notifier.notify_all();
  }

  const int expected_remaining = NWAITERS - expected_first;

  size_t remaining_now = notifier.num_waiters();
  if(remaining_now != static_cast<size_t>(expected_remaining)) {
    fail("wrong number of committed waiters immediately after notification");
  }

  deadline = std::chrono::steady_clock::now() + CASE_TIMEOUT;

  while(true) {
    int w = woke.load(std::memory_order_acquire);

    if(w > expected_first) {
      fail("too many threads woke after first notification");
    }

    size_t remaining = notifier.num_waiters();
    if(remaining < static_cast<size_t>(expected_remaining)) {
      fail("first notification released more waiters than expected");
    }
    if(remaining > static_cast<size_t>(expected_remaining)) {
      fail("first notification released fewer waiters than expected");
    }

    if(w == expected_first) {
      break;
    }

    if(timed_out(deadline)) {
      fail("timeout waiting for expected first-notification wakeups");
    }

    spin_pause();
  }

  auto stable_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
  while(std::chrono::steady_clock::now() < stable_until) {
    if(woke.load(std::memory_order_acquire) > expected_first) {
      fail("extra waiter woke after expected first-notification count");
    }
    if(notifier.num_waiters() != static_cast<size_t>(expected_remaining)) {
      fail("committed waiter count changed unexpectedly after first notification");
    }
    spin_pause();
  }

  if(expected_remaining != 0) {
    notifier.notify_all();

    if(notifier.num_waiters() != 0) {
      fail("notify_all did not release all remaining committed waiters");
    }

    deadline = std::chrono::steady_clock::now() + CASE_TIMEOUT;

    while(true) {
      int w = woke.load(std::memory_order_acquire);

      if(w > NWAITERS) {
        fail("too many total wakeups");
      }

      if(w == NWAITERS) {
        break;
      }

      if(timed_out(deadline)) {
        fail("timeout waiting for cleanup notify_all wakeups");
      }

      spin_pause();
    }
  }

  for(auto& t : threads) {
    t.join();
  }

  if(woke.load(std::memory_order_acquire) != NWAITERS) {
    fail("final wakeup count is not exactly the number of worker threads");
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still reports committed waiters after all joins");
  }
}

}  // namespace

int main() {
  const auto stop = std::chrono::steady_clock::now() + TEST_BUDGET;

  for(int round=1; round<=MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() >= stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    run_case((round - 1) % 3);
  }

  return 0;
}

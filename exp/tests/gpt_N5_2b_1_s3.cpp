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

constexpr size_t WAITER_COUNT = 32;
constexpr size_t PARTIAL_WAKE_COUNT = 17;
constexpr int MAX_ROUNDS = 500;

enum class Mode {
  notify_all,
  notify_n,
  notify_one_loop
};

template <typename Pred>
void wait_until_or_fail(Pred&& pred, std::chrono::steady_clock::time_point deadline, const char* why) {
  while(std::chrono::steady_clock::now() < deadline) {
    if(pred()) {
      return;
    }
    std::this_thread::yield();
  }
  if(pred()) {
    return;
  }
  fail(why);
}

void wait_for_all_committed(
  tf::NonblockingNotifier& notifier,
  std::atomic<int>& woke
) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);

  wait_until_or_fail([&] {
    if(woke.load(std::memory_order_acquire) != 0) {
      fail("a thread woke before any notification");
    }
    return notifier.num_waiters() == WAITER_COUNT;
  }, deadline, "timeout waiting for all threads to enter committed waiter state");
}

void wait_for_exact_wake_count(
  tf::NonblockingNotifier& notifier,
  std::atomic<int>& woke,
  size_t expected_woke,
  size_t expected_remaining_waiters,
  const char* timeout_why
) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);

  wait_until_or_fail([&] {
    const int w = woke.load(std::memory_order_acquire);
    if(w < 0) {
      fail("woke counter became negative");
    }
    if(static_cast<size_t>(w) > expected_woke) {
      fail("more threads woke than expected");
    }

    const size_t nw = notifier.num_waiters();
    if(nw < expected_remaining_waiters) {
      fail("more waiters were unparked than expected");
    }

    return static_cast<size_t>(w) == expected_woke && nw == expected_remaining_waiters;
  }, deadline, timeout_why);
}

void run_case(Mode mode) {
  tf::NonblockingNotifier notifier(WAITER_COUNT);
  std::atomic<int> go {0};
  std::atomic<int> woke {0};
  std::vector<std::thread> threads;
  threads.reserve(WAITER_COUNT);

  for(size_t i = 0; i < WAITER_COUNT; ++i) {
    threads.emplace_back([&, i] {
      while(go.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(i);

      // The test predicate is intentionally false.  Every worker must proceed
      // into commit_wait and block until the main thread notifies it.
      notifier.commit_wait(i);

      woke.fetch_add(1, std::memory_order_acq_rel);
    });
  }

  go.store(1, std::memory_order_release);

  // Required property: no notification is issued until every worker is fully
  // committed and observable as a waiter.
  wait_for_all_committed(notifier, woke);

  size_t expected = WAITER_COUNT;

  if(mode == Mode::notify_all) {
    notifier.notify_all();
    expected = WAITER_COUNT;
  }
  else if(mode == Mode::notify_n) {
    notifier.notify_n(PARTIAL_WAKE_COUNT);
    expected = PARTIAL_WAKE_COUNT;
  }
  else {
    for(size_t i = 0; i < PARTIAL_WAKE_COUNT; ++i) {
      notifier.notify_one();
    }
    expected = PARTIAL_WAKE_COUNT;
  }

  wait_for_exact_wake_count(
    notifier,
    woke,
    expected,
    WAITER_COUNT - expected,
    "timeout waiting for exactly the notified threads to wake"
  );

  if(expected != WAITER_COUNT) {
    notifier.notify_all();

    wait_for_exact_wake_count(
      notifier,
      woke,
      WAITER_COUNT,
      0,
      "timeout waiting for remaining waiters to wake"
    );
  }

  for(auto& t : threads) {
    if(t.joinable()) {
      t.join();
    }
  }

  if(static_cast<size_t>(woke.load(std::memory_order_acquire)) != WAITER_COUNT) {
    fail("final woke count did not equal waiter count");
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still reports committed waiters after all joins");
  }
}

}  // namespace

int main() {
  const auto stop = std::chrono::steady_clock::now() + std::chrono::seconds(12);

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() >= stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    run_case(Mode::notify_all);
    run_case(Mode::notify_n);
    run_case(Mode::notify_one_loop);
  }

  return 0;
}

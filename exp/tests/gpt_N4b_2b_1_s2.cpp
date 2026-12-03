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

constexpr size_t NUM_WAITERS = 32;
constexpr int MAX_ROUNDS = 1000;

const auto PHASE_TIMEOUT = std::chrono::seconds(3);
const auto RUN_TIMEOUT   = std::chrono::seconds(15);

void wait_for_exact_count(
  std::atomic<size_t>& count,
  size_t expected,
  const char* timeout_msg,
  const char* too_many_msg
) {
  const auto deadline = std::chrono::steady_clock::now() + PHASE_TIMEOUT;

  for (;;) {
    const size_t observed = count.load(std::memory_order_acquire);

    if (observed > expected) {
      fail(too_many_msg);
    }

    if (observed == expected) {
      return;
    }

    if (std::chrono::steady_clock::now() >= deadline) {
      fail(timeout_msg);
    }

    std::this_thread::yield();
  }
}

void wait_until_all_committed(
  tf::NonblockingNotifier& notifier,
  std::atomic<size_t>& woke
) {
  const auto deadline = std::chrono::steady_clock::now() + PHASE_TIMEOUT;

  for (;;) {
    if (woke.load(std::memory_order_acquire) != 0) {
      fail("a waiter returned before any notification");
    }

    if (notifier.num_waiters() == NUM_WAITERS) {
      return;
    }

    if (std::chrono::steady_clock::now() >= deadline) {
      fail("timeout waiting for all threads to enter committed waiter state");
    }

    std::this_thread::yield();
  }
}

void run_round(int round) {
  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  tf::NonblockingNotifier notifier(NUM_WAITERS);

  std::atomic<bool> start {false};
  std::atomic<bool> predicate {false};
  std::atomic<size_t> woke {0};

  std::vector<std::thread> threads;
  threads.reserve(NUM_WAITERS);

  for (size_t wid = 0; wid < NUM_WAITERS; ++wid) {
    threads.emplace_back([&, wid] {
      while (!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(wid);

      if (predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(wid);
      }
      else {
        notifier.commit_wait(wid);
      }

      woke.fetch_add(1, std::memory_order_acq_rel);
    });
  }

  start.store(true, std::memory_order_release);

  // This is the key part of the test: do not notify until every thread has
  // actually reached the committed/kWaiting state.
  wait_until_all_committed(notifier, woke);

  if (woke.load(std::memory_order_acquire) != 0) {
    fail("waiter returned before notification after all waiters committed");
  }

  const int mode = round % 3;
  size_t expected_first_wake = 0;

  predicate.store(true, std::memory_order_seq_cst);

  if (mode == 0) {
    expected_first_wake = 1;
    notifier.notify_one();
  }
  else if (mode == 1) {
    expected_first_wake = NUM_WAITERS / 2 + 1;
    notifier.notify_n(expected_first_wake);
  }
  else {
    expected_first_wake = NUM_WAITERS;
    notifier.notify_all();
  }

  const size_t expected_remaining_waiters = NUM_WAITERS - expected_first_wake;
  const size_t observed_remaining_waiters = notifier.num_waiters();

  if (observed_remaining_waiters != expected_remaining_waiters) {
    fail("wrong number of committed waiters immediately after notification");
  }

  wait_for_exact_count(
    woke,
    expected_first_wake,
    "timeout waiting for the expected notified waiters to wake",
    "too many waiters woke after notification"
  );

  if (expected_first_wake < NUM_WAITERS) {
    if (notifier.num_waiters() != expected_remaining_waiters) {
      fail("wrong number of waiters remained blocked after partial notification");
    }

    notifier.notify_all();

    if (notifier.num_waiters() != 0) {
      fail("notify_all did not remove all remaining committed waiters");
    }

    wait_for_exact_count(
      woke,
      NUM_WAITERS,
      "timeout waiting for cleanup notify_all to wake remaining waiters",
      "more waiters woke than exist"
    );
  }

  for (auto& t : threads) {
    t.join();
  }

  if (woke.load(std::memory_order_acquire) != NUM_WAITERS) {
    fail("wrong final number of woken waiters");
  }
}

}  // namespace

int main() {
  const auto stop_time = std::chrono::steady_clock::now() + RUN_TIMEOUT;

  for (int round = 0; round < MAX_ROUNDS; ++round) {
    if (std::chrono::steady_clock::now() >= stop_time) {
      break;
    }
    run_round(round);
  }

  return 0;
}

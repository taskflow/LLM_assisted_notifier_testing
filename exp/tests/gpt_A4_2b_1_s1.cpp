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

using clock_type = std::chrono::steady_clock;

constexpr int NUM_WAITERS = 32;
constexpr int NUM_ROUNDS = 500;

void wait_for_exact(
  std::atomic<int>& value,
  int expected,
  clock_type::time_point deadline,
  const char* timeout_msg,
  const char* over_msg
) {
  for (;;) {
    int v = value.load(std::memory_order_acquire);
    if (v == expected) {
      return;
    }
    if (v > expected) {
      fail(over_msg);
    }
    if (clock_type::now() >= deadline) {
      fail(timeout_msg);
    }
    std::this_thread::yield();
  }
}

void wait_for_waiter_count(
  tf::AtomicNotifier& notifier,
  size_t expected,
  clock_type::time_point deadline
) {
  for (;;) {
    size_t n = notifier.num_waiters();
    if (n == expected) {
      return;
    }
    if (n > expected) {
      fail("notifier reports too many waiters");
    }
    if (clock_type::now() >= deadline) {
      fail("timeout waiting for all waiters to be registered");
    }
    std::this_thread::yield();
  }
}

}  // namespace

int main() {
  const auto global_deadline = clock_type::now() + std::chrono::seconds(24);

  for (int round = 0; round < NUM_ROUNDS; ++round) {
    if (clock_type::now() >= global_deadline) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(NUM_WAITERS);

    std::atomic<int> prepared{0};
    std::atomic<int> committing{0};
    std::atomic<int> awakened{0};
    std::atomic<int> cancelled{0};
    std::atomic<bool> enter_commit{false};

    std::vector<std::thread> threads;
    threads.reserve(NUM_WAITERS);

    for (int i = 0; i < NUM_WAITERS; ++i) {
      threads.emplace_back([&, i] {
        notifier.prepare_wait(static_cast<size_t>(i));

        prepared.fetch_add(1, std::memory_order_release);

        while (!enter_commit.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        committing.fetch_add(1, std::memory_order_release);

        notifier.commit_wait(static_cast<size_t>(i));

        int old_awakened = awakened.fetch_add(1, std::memory_order_acq_rel);
        if (old_awakened < 0 || old_awakened >= NUM_WAITERS) {
          fail("more threads woke than expected");
        }

        notifier.cancel_wait(static_cast<size_t>(i));
        cancelled.fetch_add(1, std::memory_order_release);
      });
    }

    const auto round_deadline = clock_type::now() + std::chrono::seconds(3);

    wait_for_exact(
      prepared,
      NUM_WAITERS,
      round_deadline,
      "timeout waiting for all waiters to prepare",
      "too many prepared waiters"
    );

    wait_for_waiter_count(
      notifier,
      static_cast<size_t>(NUM_WAITERS),
      round_deadline
    );

    enter_commit.store(true, std::memory_order_release);

    wait_for_exact(
      committing,
      NUM_WAITERS,
      round_deadline,
      "timeout waiting for all waiters to enter committed wait",
      "too many waiters entered committed wait"
    );

    // Give every thread that has announced it is committing time to actually
    // block inside commit_wait.  If notify_all has a lost-wakeup bug such as
    // notifying before advancing the epoch, these already-parked waiters will
    // remain asleep and the timeout below will report the bug.
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    if (awakened.load(std::memory_order_acquire) != 0) {
      fail("a waiter woke before notify_all");
    }

    notifier.notify_all();

    wait_for_exact(
      awakened,
      NUM_WAITERS,
      round_deadline,
      "timeout waiting for notify_all to wake every waiter",
      "notify_all woke more threads than expected"
    );

    wait_for_exact(
      cancelled,
      NUM_WAITERS,
      round_deadline,
      "timeout waiting for every awakened waiter to cancel",
      "too many waiters cancelled"
    );

    for (auto& t : threads) {
      t.join();
    }

    if (awakened.load(std::memory_order_acquire) != NUM_WAITERS) {
      fail("wrong final number of awakened waiters");
    }

    if (cancelled.load(std::memory_order_acquire) != NUM_WAITERS) {
      fail("wrong final number of cancelled waiters");
    }

    if (notifier.num_waiters() != 0) {
      fail("notifier still reports waiters after all threads joined");
    }
  }

  return 0;
}

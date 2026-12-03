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

inline void check_deadline(const Clock::time_point& deadline, const char* why) {
  if(Clock::now() > deadline) {
    fail(why);
  }
}

inline void spin_until_at_least(
  const std::atomic<int>& value,
  int target,
  const Clock::time_point& deadline,
  const char* why
) {
  while(value.load(std::memory_order_acquire) < target) {
    check_deadline(deadline, why);
    std::this_thread::yield();
  }
}

}  // namespace

int main() {
  constexpr int ROUNDS = 96;
  constexpr int WAITERS = 64;

  const auto global_deadline = Clock::now() + std::chrono::seconds(23);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    // Do not start a new large round if we are already close to the limit.
    if(Clock::now() + std::chrono::seconds(2) > global_deadline) {
      return 0;
    }

    tf::AtomicNotifier notifier(WAITERS);

    std::atomic<int> entered_commit {0};
    std::atomic<int> completed {0};

    std::atomic<int> notifiers_ready {0};
    std::atomic<int> notifiers_returned {0};
    std::atomic<int> start_notifiers {0};

    std::vector<std::thread> waiter_threads;
    waiter_threads.reserve(WAITERS);

    for(int i = 0; i < WAITERS; ++i) {
      waiter_threads.emplace_back([&, i] {
        notifier.prepare_wait(static_cast<size_t>(i));

        // Publish that this waiter is about to enter commit_wait.  The main
        // thread waits for all waiters to reach this point, then gives them
        // time to actually park in atomic::wait before issuing notifications.
        entered_commit.fetch_add(1, std::memory_order_release);

        notifier.commit_wait(static_cast<size_t>(i));

        completed.fetch_add(1, std::memory_order_release);
      });
    }

    spin_until_at_least(
      entered_commit,
      WAITERS,
      global_deadline,
      "timeout waiting for waiters to enter commit_wait"
    );

    if(notifier.num_waiters() != static_cast<size_t>(WAITERS)) {
      fail("prepare_wait did not publish the expected number of waiters");
    }

    // The previous test notified in the prepare_wait -> commit_wait window,
    // which avoids the lost-wake race.  Here we deliberately wait a little so
    // that most or all waiters are blocked inside atomic::wait.
    std::this_thread::sleep_for(std::chrono::milliseconds(2));

    std::vector<std::thread> notifier_threads;
    notifier_threads.reserve(WAITERS);

    for(int i = 0; i < WAITERS; ++i) {
      notifier_threads.emplace_back([&] {
        notifiers_ready.fetch_add(1, std::memory_order_release);

        while(!start_notifiers.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        notifier.notify_one();

        notifiers_returned.fetch_add(1, std::memory_order_release);
      });
    }

    spin_until_at_least(
      notifiers_ready,
      WAITERS,
      global_deadline,
      "timeout waiting for notifier threads to become ready"
    );

    // Start many notify_one calls concurrently.  In the buggy implementation
    // each call performs atomic::notify_one before advancing the epoch, greatly
    // increasing the chance that a woken waiter observes the old epoch and
    // goes back to sleep with no later wake.
    start_notifiers.store(1, std::memory_order_release);

    spin_until_at_least(
      notifiers_returned,
      WAITERS,
      global_deadline,
      "notify_one did not return"
    );

    for(auto& t : notifier_threads) {
      t.join();
    }

    const auto wake_deadline = Clock::now() + std::chrono::milliseconds(1500);

    while(completed.load(std::memory_order_acquire) < WAITERS) {
      if(Clock::now() > wake_deadline) {
        fail("lost wake: notify_one returned but not all waiters left commit_wait");
      }
      check_deadline(global_deadline, "global timeout while waiting for waiters");
      std::this_thread::yield();
    }

    for(auto& t : waiter_threads) {
      t.join();
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter count is nonzero after all waiters returned");
    }
  }

  return 0;
}

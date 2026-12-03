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

static bool wait_until_value(
  std::atomic<int>& value,
  int expected,
  std::chrono::steady_clock::time_point deadline
) {
  unsigned spins = 0;
  while(value.load(std::memory_order_acquire) != expected) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    if((++spins & 63u) == 0u) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

int main() {
  using clock = std::chrono::steady_clock;

  constexpr int ROUNDS = 256;
  constexpr auto PER_STEP_TIMEOUT = std::chrono::seconds(2);
  const auto global_deadline = clock::now() + std::chrono::seconds(22);

  for(int round = 0; round < ROUNDS; ++round) {
    if(clock::now() + 2 * PER_STEP_TIMEOUT >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    // phase:
    //   0 = waiter not yet prepared
    //   1 = waiter has returned from prepare_wait and is deliberately held
    //       before commit_wait
    //   2 = main has called notify_one during that prewait/commit window
    std::atomic<int> phase{0};
    std::atomic<int> done{0};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      phase.store(1, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
      }

      // The notify_one call has already observed this thread as a prewaiter.
      // A correct implementation must treat this commit as already notified
      // and must not park indefinitely.
      notifier.commit_wait(0);

      done.store(1, std::memory_order_release);
    });

    if(!wait_until_value(phase, 1, clock::now() + PER_STEP_TIMEOUT)) {
      fail("waiter did not reach prepare_wait");
    }

    // This is the targeted interleaving: notify after prepare_wait has
    // published the prewaiter, but before the waiter is allowed to call
    // commit_wait.
    notifier.notify_one();

    phase.store(2, std::memory_order_release);

    if(!wait_until_value(done, 1, clock::now() + PER_STEP_TIMEOUT)) {
      fail("commit_wait did not return after notify_one during the prepare/commit window");
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("notifier retained a committed waiter after the prewait notification was consumed");
    }
  }

  return 0;
}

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

static bool wait_phase_at_least(
  const std::atomic<int>& phase,
  int target,
  std::chrono::milliseconds timeout
) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  unsigned spins = 0;

  while(std::chrono::steady_clock::now() < deadline) {
    if(phase.load(std::memory_order_acquire) >= target) {
      return true;
    }

    if(++spins < 1000) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }

  return phase.load(std::memory_order_acquire) >= target;
}

int main() {
  constexpr int ROUNDS = 500;

  for(int round = 1; round <= ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);
    std::atomic<int> phase {0};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      // The waiter is now in the pre-waiting stage.  Main must notify_one
      // before this thread is allowed to enter commit_wait.
      phase.store(1, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) < 2) {
        std::this_thread::yield();
      }

      // Mark the exact transition point: prepare_wait has completed, the
      // notifier call has completed, and commit_wait is about to run.
      phase.store(3, std::memory_order_release);

      notifier.commit_wait(0);

      phase.store(4, std::memory_order_release);
    });

    if(!wait_phase_at_least(phase, 1, std::chrono::seconds(3))) {
      fail("waiter did not reach the pre-waiting stage");
    }

    if(notifier.num_waiters() != 0) {
      fail("prepare_wait created a committed waiter");
    }

    // This is the targeted interleaving: notify while the waiter is between
    // prepare_wait and commit_wait.  A correct implementation consumes the
    // pre-waiter and causes the following commit_wait to return immediately.
    notifier.notify_one();

    phase.store(2, std::memory_order_release);

    if(!wait_phase_at_least(phase, 3, std::chrono::seconds(3))) {
      fail("waiter did not enter the prepare_wait-to-commit_wait transition");
    }

    if(!wait_phase_at_least(phase, 4, std::chrono::seconds(3))) {
      notifier.notify_all();

      if(wait_phase_at_least(phase, 4, std::chrono::seconds(1))) {
        waiter.join();
        fail("commit_wait blocked until a second notification after pre-wait notify_one");
      }

      fail("commit_wait did not return after notify_one during pre-wait");
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("waiter remained committed after pre-wait notification");
    }
  }

  return 0;
}

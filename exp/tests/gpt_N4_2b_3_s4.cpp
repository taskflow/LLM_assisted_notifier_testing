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

static bool wait_for_at_least(
  std::atomic<int>& phase,
  int target,
  std::chrono::milliseconds timeout
) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while(std::chrono::steady_clock::now() < deadline) {
    if(phase.load(std::memory_order_acquire) >= target) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return phase.load(std::memory_order_acquire) >= target;
}

int main() {
  using namespace std::chrono_literals;

  // One forced interleaving is enough for this transition: the waiter has
  // prepared and has rechecked the predicate while false, then the notifier
  // sets the predicate and calls notify_one before commit_wait begins.
  constexpr int ROUNDS = 8;

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);
    std::atomic<bool> predicate {false};
    std::atomic<int> phase {0};

    // phase values:
    // 0: not started
    // 1: prepare_wait has returned; waiter is in the pre-waiting stage
    // 2: main permits the waiter to recheck the predicate
    // 3: waiter rechecked predicate as false and is paused just before commit_wait
    // 4: notify_one has run during the prepare/commit window; waiter may commit
    // 5: commit_wait returned
    // 6: waiter unexpectedly cancelled
    std::thread waiter([&] {
      if(predicate.load(std::memory_order_acquire)) {
        phase.store(5, std::memory_order_release);
        return;
      }

      notifier.prepare_wait(0);
      phase.store(1, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) < 2) {
        std::this_thread::yield();
      }

      // This is the protocol-required predicate recheck.  Main has not set the
      // predicate yet, so the waiter legitimately proceeds toward commit_wait.
      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        phase.store(6, std::memory_order_release);
        return;
      }

      phase.store(3, std::memory_order_release);

      // Hold the waiter in the precise window between the recheck and
      // commit_wait so main can notify while the waiter is still a prewaiter.
      while(phase.load(std::memory_order_acquire) < 4) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);
      phase.store(5, std::memory_order_release);
    });

    if(!wait_for_at_least(phase, 1, 5s)) {
      fail("waiter did not reach prepare_wait");
    }

    phase.store(2, std::memory_order_release);

    if(!wait_for_at_least(phase, 3, 5s)) {
      fail("waiter did not reach the prepare-to-commit window");
    }

    predicate.store(true, std::memory_order_release);
    notifier.notify_one();
    phase.store(4, std::memory_order_release);

    if(!wait_for_at_least(phase, 5, 5s)) {
      fail("commit_wait did not return after notify_one observed a prewaiter");
    }

    const int final_phase = phase.load(std::memory_order_acquire);
    if(final_phase == 6) {
      fail("waiter cancelled instead of committing in the targeted window");
    }
    if(final_phase != 5) {
      fail("waiter ended in an unexpected phase");
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("notifier retained a committed waiter after the prewait notification");
    }
  }

  return 0;
}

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

int main() {
  using clock = std::chrono::steady_clock;

  constexpr int MAX_ROUNDS = 1000;
  const auto global_deadline = clock::now() + std::chrono::seconds(23);
  const auto per_wait = std::chrono::seconds(10);

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(clock::now() + std::chrono::milliseconds(100) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};
    std::atomic<bool> proceed_to_commit {false};

    // 0: not started
    // 1: prepare_wait done, predicate rechecked false, paused before commit_wait
    // 2: entering commit_wait
    // 3: commit_wait returned
    std::atomic<int> stage {0};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_acquire)) {
        fail("predicate unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);

      // This is the required second predicate check in the two-phase protocol.
      // It must still be false; the main thread will notify only after we publish
      // that we are in the prepare_wait -> commit_wait window.
      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        fail("predicate changed before controlled notification");
      }

      stage.store(1, std::memory_order_release);

      while(!proceed_to_commit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      stage.store(2, std::memory_order_release);
      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_acquire)) {
        fail("commit_wait returned before the notified predicate became true");
      }

      stage.store(3, std::memory_order_release);
    });

    auto deadline = clock::now() + per_wait;
    if(deadline > global_deadline) {
      deadline = global_deadline;
    }

    while(stage.load(std::memory_order_acquire) < 1) {
      if(clock::now() >= deadline) {
        fail("waiter did not reach the prepare_wait to commit_wait transition");
      }
      std::this_thread::yield();
    }

    // Interleave the notifier exactly in the window after prepare_wait and
    // after the waiter has rechecked the predicate false, but before commit_wait.
    predicate.store(true, std::memory_order_release);
    notifier.notify_one();

    // Now allow the waiter to call commit_wait. A correct implementation must
    // observe that the pre-waiter was already notified and must not park.
    proceed_to_commit.store(true, std::memory_order_release);

    deadline = clock::now() + per_wait;
    if(deadline > global_deadline) {
      deadline = global_deadline;
    }

    while(stage.load(std::memory_order_acquire) != 3) {
      if(clock::now() >= deadline) {
        fail("notify_one during prepare_wait/commit_wait window was lost");
      }
      std::this_thread::yield();
    }

    waiter.join();
  }

  return 0;
}

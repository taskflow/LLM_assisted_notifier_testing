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

template <typename Pred>
bool spin_until(Pred&& pred, std::chrono::steady_clock::time_point deadline) {
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

int main() {
  using clock = std::chrono::steady_clock;

  constexpr int ROUNDS = 500;
  const auto global_deadline = clock::now() + std::chrono::seconds(23);

  for(int round = 1; round <= ROUNDS; ++round) {
    if(clock::now() >= global_deadline) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};
    std::atomic<bool> allow_commit {false};

    // stage:
    //   0: waiter not yet in the targeted window
    //   1: waiter has called prepare_wait, rechecked predicate as false,
    //      and is paused immediately before commit_wait
    //   2: waiter returned from commit_wait
    std::atomic<int> stage {0};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_relaxed)) {
        fail("predicate was true before prepare_wait");
      }

      notifier.prepare_wait(0);

      // This is the required second predicate check in the two-phase protocol.
      // It must still be false so the following notify_one is interleaved in
      // the narrow window after this check but before commit_wait.
      if(predicate.load(std::memory_order_relaxed)) {
        notifier.cancel_wait(0);
        fail("predicate changed before the controlled notifier call");
      }

      stage.store(1, std::memory_order_release);

      while(!allow_commit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_relaxed)) {
        fail("commit_wait returned before the notifying predicate was visible");
      }

      stage.store(2, std::memory_order_release);
    });

    const auto phase_deadline = clock::now() + std::chrono::seconds(2);

    if(!spin_until([&] {
          return stage.load(std::memory_order_acquire) == 1;
        }, phase_deadline)) {
      fail("waiter did not reach the prepare_wait-to-commit_wait window");
    }

    // The notifier call is deliberately made after the waiter has completed
    // prepare_wait and its second predicate check, but before commit_wait.
    predicate.store(true, std::memory_order_relaxed);
    notifier.notify_one();

    allow_commit.store(true, std::memory_order_release);

    if(!spin_until([&] {
          return stage.load(std::memory_order_acquire) == 2;
        }, phase_deadline)) {
      fail("lost wakeup: commit_wait did not return after notify_one in prewait window");
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("waiter remained committed after prewait notification");
    }
  }

  return 0;
}

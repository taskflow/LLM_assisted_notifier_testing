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
  std::atomic<int>& x,
  int value,
  std::chrono::steady_clock::time_point deadline
) {
  while(x.load(std::memory_order_acquire) != value) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

int main() {
  constexpr int ROUNDS = 1000;
  const auto global_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(22);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    if(std::chrono::steady_clock::now() >= global_deadline) {
      return 0;
    }

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};

    // stage:
    //   0 = worker not yet in the target window
    //   1 = worker has called prepare_wait, rechecked predicate as false,
    //       and is paused immediately before commit_wait
    //   2 = main has set predicate and called notify_one; worker may commit
    //   3 = commit_wait returned
    std::atomic<int> stage {0};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_acquire)) {
        fail("predicate unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);

      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        fail("predicate became true before the intended notify window");
      }

      stage.store(1, std::memory_order_release);

      while(stage.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_acquire)) {
        fail("commit_wait returned but predicate was not visible");
      }

      stage.store(3, std::memory_order_release);
    });

    const auto stage1_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    if(!wait_until_value(stage, 1, stage1_deadline)) {
      fail("waiter did not reach prepare/commit window");
    }

    // This is the targeted interleaving: the waiter is in the gap after
    // prepare_wait and after its second predicate check, but before commit_wait.
    predicate.store(true, std::memory_order_release);
    notifier.notify_one();

    stage.store(2, std::memory_order_release);

    const auto stage3_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    if(!wait_until_value(stage, 3, stage3_deadline)) {
      fail("commit_wait did not return after notify_one during prepare/commit window");
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("waiter remained registered after commit_wait returned");
    }
  }

  return 0;
}

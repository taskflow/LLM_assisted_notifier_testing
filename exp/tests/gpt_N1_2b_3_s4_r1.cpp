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

static bool wait_until_value_relaxed(
  std::atomic<int>& x,
  int value,
  std::chrono::steady_clock::time_point deadline
) {
  while(x.load(std::memory_order_relaxed) != value) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

int main() {
  constexpr int ROUNDS = 20000;
  const auto global_deadline =
    std::chrono::steady_clock::now() + std::chrono::seconds(24);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    if(std::chrono::steady_clock::now() >= global_deadline) {
      return 0;
    }

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};

    // Deliberately use relaxed ordering for this test-side choreography.
    //
    // The previous test used release/acquire on this variable, which created a
    // happens-before edge from the waiter after prepare_wait() to the notifying
    // thread before notify_one().  That extra ordering can make a broken
    // prepare_wait()/notify_one() protocol look correct.
    //
    // stage:
    //   0 = waiter not yet in the target window
    //   1 = waiter has called prepare_wait(), rechecked predicate as false,
    //       and is paused immediately before commit_wait()
    //   2 = main has set predicate and called notify_one(); waiter may commit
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

      stage.store(1, std::memory_order_relaxed);

      while(stage.load(std::memory_order_relaxed) != 2) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_acquire)) {
        fail("commit_wait returned but predicate was not visible");
      }

      stage.store(3, std::memory_order_relaxed);
    });

    const auto stage1_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);

    if(!wait_until_value_relaxed(stage, 1, stage1_deadline)) {
      fail("waiter did not reach prepare/commit window");
    }

    // Target interleaving:
    //   waiter has executed prepare_wait()
    //   waiter has rechecked predicate and observed false
    //   notifier now sets predicate and calls notify_one()
    //
    // The relaxed stage variable must not provide the ordering that the
    // notifier's own protocol is responsible for providing.
    predicate.store(true, std::memory_order_release);
    notifier.notify_one();

    stage.store(2, std::memory_order_relaxed);

    const auto stage3_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);

    while(stage.load(std::memory_order_relaxed) != 3) {
      if(notifier.num_waiters() != 0) {
        fail("waiter parked even though notify_one was issued during the prepare/commit window");
      }

      if(std::chrono::steady_clock::now() >= stage3_deadline) {
        fail("commit_wait did not return after notify_one during prepare/commit window");
      }

      std::this_thread::yield();
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("waiter remained registered after commit_wait returned");
    }
  }

  return 0;
}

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

static bool wait_until_at_least(
  std::atomic<int>& value,
  int target,
  std::chrono::steady_clock::time_point deadline
) {
  while(value.load(std::memory_order_acquire) < target) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

int main() {
  constexpr int MAX_ROUNDS = 2000;

  const auto test_start = std::chrono::steady_clock::now();
  const auto soft_stop  = test_start + std::chrono::seconds(20);

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() >= soft_stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};

    // stage:
    //   0: waiter not yet in the controlled window
    //   1: waiter has called prepare_wait and has rechecked predicate == false
    //   2: main has set predicate and called notify_one while waiter is prewaiting
    //   3: waiter returned from commit_wait
    std::atomic<int> stage {0};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_seq_cst)) {
        fail("predicate true before waiter starts");
      }

      notifier.prepare_wait(0);

      // This is the required protocol recheck after prepare_wait.  It must be
      // false here because the main thread has not yet been allowed to notify.
      if(predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        fail("predicate changed before controlled notify");
      }

      // The waiter is now precisely in the prepare_wait -> commit_wait window.
      stage.store(1, std::memory_order_release);
      stage.notify_one();

      int observed = stage.load(std::memory_order_acquire);
      while(observed < 2) {
        stage.wait(observed, std::memory_order_acquire);
        observed = stage.load(std::memory_order_acquire);
      }

      if(!predicate.load(std::memory_order_seq_cst)) {
        fail("predicate not visible after notifier handoff");
      }

      // notify_one has already run while this waiter was in the pre-waiting
      // stage.  A correct implementation must consume that notification by
      // advancing the epoch, so commit_wait must return without parking.
      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_seq_cst)) {
        fail("commit_wait returned while predicate was false");
      }

      stage.store(3, std::memory_order_release);
      stage.notify_one();
    });

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    if(!wait_until_at_least(stage, 1, deadline)) {
      fail("waiter did not reach prepare/commit window");
    }

    // Interleave the notifier call during the controlled window: the waiter has
    // prepared and has already rechecked the predicate as false, but it is not
    // allowed to call commit_wait until after this notify_one returns.
    predicate.store(true, std::memory_order_seq_cst);
    notifier.notify_one();

    stage.store(2, std::memory_order_release);
    stage.notify_one();

    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    if(!wait_until_at_least(stage, 3, deadline)) {
      fail("commit_wait blocked after notify_one during prewait window");
    }

    waiter.join();
  }

  return 0;
}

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
  constexpr int ROUNDS = 100;

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);

    tf::NonblockingNotifier notifier(1);
    std::atomic<bool> predicate {false};

    // stage:
    //   0: waiter not yet in the controlled window
    //   1: waiter has completed prepare_wait and rechecked predicate as false
    //   2: notifier has set predicate and returned from notify_one
    //   3: waiter returned from commit_wait
    std::atomic<int> stage {0};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_seq_cst)) {
        fail("predicate unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);

      if(predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        fail("predicate became true before the controlled notify_one");
      }

      stage.store(1, std::memory_order_release);

      while(stage.load(std::memory_order_acquire) < 2) {
        std::this_thread::yield();
      }

      // The notify_one call has happened while this waiter was between
      // prepare_wait and commit_wait.  A correct implementation must make this
      // commit return immediately rather than park and lose the wakeup.
      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_seq_cst)) {
        fail("commit_wait returned even though the predicate was not published");
      }

      stage.store(3, std::memory_order_release);
    });

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);

    if(!wait_until_at_least(stage, 1, deadline)) {
      fail("waiter did not reach the prepare_wait-to-commit_wait window");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter became committed before commit_wait was allowed to run");
    }

    std::thread notifying_thread([&] {
      predicate.store(true, std::memory_order_seq_cst);
      notifier.notify_one();
      stage.store(2, std::memory_order_release);
    });

    if(!wait_until_at_least(stage, 3, deadline)) {
      int s = stage.load(std::memory_order_acquire);
      if(s == 1) {
        fail("notify_one did not complete while a pre-waiter was present");
      }
      if(s == 2) {
        fail("commit_wait parked after notify_one observed the pre-waiter");
      }
      fail("waiter did not complete the prepare_wait/commit_wait transition");
    }

    notifying_thread.join();
    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("notifier retained a committed waiter after the pre-wait notification");
    }
  }

  return 0;
}

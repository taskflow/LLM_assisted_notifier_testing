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

  constexpr int MAX_ROUNDS = 2000;
  constexpr auto TOTAL_BUDGET = std::chrono::seconds(17);
  constexpr auto ROUND_TIMEOUT = std::chrono::seconds(5);

  const auto stop_time = clock::now() + TOTAL_BUDGET;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(clock::now() >= stop_time) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};

    // phase:
    //   0 = not started
    //   1 = waiter has called prepare_wait and has rechecked predicate as false;
    //       it is now deliberately paused immediately before commit_wait
    //   2 = notifier has set predicate and completed notify_one
    //   3 = waiter returned from commit_wait
    std::atomic<int> phase {0};
    std::atomic<bool> notifier_done {false};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_seq_cst)) {
        fail("predicate was unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);

      // This is the required second predicate check in the two-phase protocol.
      // It must still be false here; the notifier is not allowed to run until
      // phase is set to 1 below.
      if(predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        fail("predicate changed before the controlled pre-commit window");
      }

      // We are now in the vulnerable transition window: prepare_wait has
      // published the pre-waiter, the predicate has been rechecked as false,
      // and commit_wait has not yet been called.
      phase.store(1, std::memory_order_seq_cst);

      while(phase.load(std::memory_order_seq_cst) != 2) {
        std::this_thread::yield();
      }

      // A correct notifier must treat the notify_one that occurred while this
      // thread was a pre-waiter as sufficient; commit_wait must not park.
      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_seq_cst)) {
        fail("commit_wait returned before the notified predicate was visible");
      }

      phase.store(3, std::memory_order_seq_cst);
    });

    std::thread notifier_thread([&] {
      const auto deadline = clock::now() + ROUND_TIMEOUT;

      while(phase.load(std::memory_order_seq_cst) != 1) {
        if(clock::now() > deadline) {
          fail("waiter did not reach the prepare_wait-to-commit_wait window");
        }
        std::this_thread::yield();
      }

      // Interleave the notification exactly after the waiter's second predicate
      // check and before its commit_wait call.
      predicate.store(true, std::memory_order_seq_cst);
      notifier.notify_one();

      notifier_done.store(true, std::memory_order_seq_cst);
      phase.store(2, std::memory_order_seq_cst);
    });

    const auto deadline = clock::now() + ROUND_TIMEOUT;

    while(phase.load(std::memory_order_seq_cst) != 3) {
      if(clock::now() > deadline) {
        if(!notifier_done.load(std::memory_order_seq_cst)) {
          fail("notifier did not complete notify_one");
        }
        fail("lost wakeup: notify_one during the pre-commit window did not let commit_wait return");
      }
      std::this_thread::yield();
    }

    waiter.join();
    notifier_thread.join();

    if(notifier.num_waiters() != 0) {
      fail("waiter remained committed after pre-wait notification");
    }
  }

  return 0;
}

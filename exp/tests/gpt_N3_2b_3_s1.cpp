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

  constexpr int MAX_ROUNDS = 300;
  constexpr auto PER_ROUND_TIMEOUT = std::chrono::seconds(5);
  const auto global_deadline = clock::now() + std::chrono::seconds(22);

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(clock::now() >= global_deadline) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    // stage:
    //   0 = waiter not yet prepared
    //   1 = waiter has completed prepare_wait and is being held before commit_wait
    //   2 = notifier has called notify_one in the prepare/commit window
    //   3 = waiter returned from commit_wait
    //   4 = waiter unexpectedly observed work and cancelled instead of committing
    std::atomic<int> stage {0};

    // A real predicate: the notifying side briefly creates work, notifies, and
    // then the work is consumed before the waiter performs its post-prepare
    // predicate check.  Therefore the waiter is allowed to proceed to
    // commit_wait, but commit_wait must not park because notify_one already
    // selected this pre-waiter.
    std::atomic<int> work {0};

    std::thread waiter([&] {
      notifier.prepare_wait(0);
      stage.store(1, std::memory_order_release);

      while(stage.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
      }

      if(work.load(std::memory_order_seq_cst) != 0) {
        notifier.cancel_wait(0);
        stage.store(4, std::memory_order_release);
        return;
      }

      notifier.commit_wait(0);
      stage.store(3, std::memory_order_release);
    });

    const auto prepared_deadline = clock::now() + PER_ROUND_TIMEOUT;
    while(stage.load(std::memory_order_acquire) != 1) {
      if(clock::now() >= prepared_deadline) {
        fail("waiter did not reach prepare_wait");
      }
      std::this_thread::yield();
    }

    // This is the targeted interleaving: notify_one runs after prepare_wait has
    // published a pre-waiter, but before that waiter is allowed to call
    // commit_wait.
    work.store(1, std::memory_order_seq_cst);
    notifier.notify_one();

    // Model another worker consuming the work before the waiter re-checks the
    // predicate.  The waiter should still not block in commit_wait; it has
    // already been notified while in the pre-wait state.
    work.store(0, std::memory_order_seq_cst);
    stage.store(2, std::memory_order_release);

    const auto committed_deadline = clock::now() + PER_ROUND_TIMEOUT;
    for(;;) {
      int s = stage.load(std::memory_order_acquire);
      if(s == 3) {
        break;
      }
      if(s == 4) {
        fail("waiter cancelled; predicate synchronization did not force the intended commit path");
      }
      if(clock::now() >= committed_deadline) {
        fail("commit_wait parked after notify_one occurred in the prepare/commit window");
      }
      std::this_thread::yield();
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("notifier retained a waiter after notified pre-wait commit returned");
    }
  }

  return 0;
}

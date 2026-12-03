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

static bool wait_for_phase(
  std::atomic<int>& phase,
  int target,
  std::chrono::milliseconds limit
) {
  const auto deadline = std::chrono::steady_clock::now() + limit;
  while(phase.load(std::memory_order_acquire) != target) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

int main() {
  constexpr int ROUNDS = 30;
  constexpr auto LIMIT = std::chrono::milliseconds(200);

  for(int round = 1; round <= ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(2);
    std::atomic<bool> predicate {false};
    std::atomic<int> phase {0};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_seq_cst)) {
        fail("predicate unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);
      phase.store(1, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
      }

      if(predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        fail("predicate changed before the controlled notifier call");
      }

      // The waiter has completed the required predicate re-check and is now
      // deliberately held in the prepare_wait -> commit_wait window.
      phase.store(3, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) != 5) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);
      phase.store(6, std::memory_order_release);
    });

    if(!wait_for_phase(phase, 1, LIMIT)) {
      fail("waiter did not reach prepare_wait");
    }

    phase.store(2, std::memory_order_release);

    if(!wait_for_phase(phase, 3, LIMIT)) {
      fail("waiter did not reach the prepare_wait/commit_wait window");
    }

    if(notifier.num_waiters() != 0) {
      fail("pre-waiter was reported as a committed waiter before commit_wait");
    }

    // Publish the predicate and notify while the waiter is between its
    // post-prepare predicate check and commit_wait.
    predicate.store(true, std::memory_order_seq_cst);

    switch(round % 3) {
      case 0:
        notifier.notify_one();
        break;
      case 1:
        notifier.notify_all();
        break;
      default:
        notifier.notify_n(1);
        break;
    }

    phase.store(5, std::memory_order_release);

    if(!wait_for_phase(phase, 6, LIMIT)) {
      fail("commit_wait blocked after notification during prepare/commit window");
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("notifier retained a committed waiter after commit_wait returned");
    }
  }

  return 0;
}

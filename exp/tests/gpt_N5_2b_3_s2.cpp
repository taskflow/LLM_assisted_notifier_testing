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

  constexpr int ROUNDS = 500;
  constexpr auto ROUND_TIMEOUT = std::chrono::seconds(2);
  const auto global_deadline = clock::now() + std::chrono::seconds(24);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);

    tf::NonblockingNotifier notifier(1);
    std::atomic<bool> predicate {false};

    // phase:
    //   0: waiter not ready
    //   1: waiter has called prepare_wait and has rechecked predicate as false
    //   2: notifier has set predicate and called notify_one
    //   3: waiter returned from commit_wait
    std::atomic<int> phase {0};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_seq_cst)) {
        fail("predicate unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);

      // This is the required second predicate check in the two-phase protocol.
      // The main thread does not notify until after this point, so this must be
      // false.  The notify_one call is then interleaved before commit_wait.
      if(predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        fail("predicate became true before the controlled notifier interleaving");
      }

      phase.store(1, std::memory_order_seq_cst);

      while(phase.load(std::memory_order_seq_cst) != 2) {
        std::this_thread::yield();
      }

      // Correct behavior: notify_one observed the prewaiter and advanced the
      // epoch, so commit_wait must notice it was already notified and return
      // without parking forever.
      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_seq_cst)) {
        fail("commit_wait returned but predicate was not set");
      }

      phase.store(3, std::memory_order_seq_cst);
    });

    const auto round_deadline = clock::now() + ROUND_TIMEOUT;

    while(phase.load(std::memory_order_seq_cst) != 1) {
      if(clock::now() > round_deadline) {
        fail("waiter did not reach the prepare_wait-to-commit_wait window");
      }
      std::this_thread::yield();
    }

    // Interleave the notifier call precisely after prepare_wait and after the
    // waiter's second predicate check, but before commit_wait.
    predicate.store(true, std::memory_order_seq_cst);
    notifier.notify_one();
    phase.store(2, std::memory_order_seq_cst);

    while(phase.load(std::memory_order_seq_cst) != 3) {
      if(clock::now() > round_deadline) {
        fail("commit_wait blocked after notify_one during prewait window");
      }
      std::this_thread::yield();
    }

    waiter.join();

    if(clock::now() > global_deadline) {
      fail("test exceeded its self-imposed time budget");
    }
  }

  return 0;
}

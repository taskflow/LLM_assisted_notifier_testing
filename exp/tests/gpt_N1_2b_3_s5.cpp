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
  using namespace std::chrono_literals;

  constexpr int ROUNDS = 5000;

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};
    std::atomic<int> phase {0};
    std::atomic<bool> returned {false};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_seq_cst)) {
        fail("predicate unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);

      if(predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        returned.store(true, std::memory_order_seq_cst);
        return;
      }

      // We are now in the exact window this test targets:
      // prepare_wait has completed and the required predicate recheck has
      // observed false, but commit_wait has not yet been called.
      phase.store(1, std::memory_order_seq_cst);

      while(phase.load(std::memory_order_seq_cst) != 2) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);
      returned.store(true, std::memory_order_seq_cst);
    });

    auto deadline = std::chrono::steady_clock::now() + 2s;
    while(phase.load(std::memory_order_seq_cst) != 1) {
      if(std::chrono::steady_clock::now() > deadline) {
        fail("waiter did not reach prepare_wait-to-commit_wait window");
      }
      std::this_thread::yield();
    }

    // Interleave the notifier while the waiter is a pre-waiter, after its
    // predicate recheck and before commit_wait.  A correct implementation must
    // account for this notify by advancing the pre-waiter's epoch, so the later
    // commit_wait returns without parking.
    predicate.store(true, std::memory_order_seq_cst);
    notifier.notify_one();

    phase.store(2, std::memory_order_seq_cst);

    deadline = std::chrono::steady_clock::now() + 2s;
    while(!returned.load(std::memory_order_seq_cst)) {
      if(std::chrono::steady_clock::now() > deadline) {
        fail("lost notify between prepare_wait and commit_wait");
      }
      std::this_thread::yield();
    }

    waiter.join();

    if(!predicate.load(std::memory_order_seq_cst)) {
      fail("predicate was not set by notifier");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter remained registered after pre-wait notification");
    }
  }

  return 0;
}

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

  constexpr int ROUNDS = 200;
  const auto global_deadline = clock::now() + std::chrono::seconds(23);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(1);

    // phase:
    //   0: waiter not yet prepared
    //   1: prepare_wait has completed; waiter is deliberately held before commit_wait
    //   2: main thread has called notify_one in the prepare/commit window
    //   3: waiter returned from commit_wait and cleaned up
    std::atomic<int> phase {0};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      phase.store(1, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);

      // The implementation shown keeps the waiter count until the user cancels.
      // Clean it up so the notifier destructor's invariant is satisfied.
      notifier.cancel_wait(0);

      phase.store(3, std::memory_order_release);
    });

    const auto prepared_deadline = clock::now() + std::chrono::seconds(5);
    while(phase.load(std::memory_order_acquire) != 1) {
      if(clock::now() > prepared_deadline || clock::now() > global_deadline) {
        fail("waiter did not reach the prepare_wait/commit_wait window");
      }
      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 1) {
      fail("prepare_wait did not register exactly one waiter");
    }

    // This is the targeted interleaving: notify while the waiter has completed
    // prepare_wait but has not yet entered commit_wait.
    notifier.notify_one();

    phase.store(2, std::memory_order_release);

    const auto done_deadline = clock::now() + std::chrono::seconds(5);
    while(phase.load(std::memory_order_acquire) != 3) {
      if(clock::now() > done_deadline || clock::now() > global_deadline) {
        fail("commit_wait missed a notify_one issued between prepare_wait and commit_wait");
      }
      std::this_thread::yield();
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("waiter count was not restored to zero after commit/cancel");
    }

    if(clock::now() > global_deadline) {
      fail("test exceeded its time budget");
    }
  }

  return 0;
}

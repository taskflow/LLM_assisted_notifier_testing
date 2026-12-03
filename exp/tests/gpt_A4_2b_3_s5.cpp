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
  constexpr int ROUNDS = 16;

  tf::AtomicNotifier notifier(1);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    std::atomic<int> phase{0};
    std::atomic<bool> go_commit{false};
    std::atomic<bool> done{false};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      // The waiter is now in the targeted window: prepare_wait has completed,
      // but commit_wait has not yet been called.
      phase.store(1, std::memory_order_release);

      while(!go_commit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      phase.store(2, std::memory_order_release);
      notifier.commit_wait(0);

      // AtomicNotifier leaves waiter-count bookkeeping to the waiter.
      notifier.cancel_wait(0);
      done.store(true, std::memory_order_release);
    });

    while(phase.load(std::memory_order_acquire) < 1) {
      if(std::chrono::steady_clock::now() > deadline) {
        fail("timeout waiting for waiter to finish prepare_wait");
      }
      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 1) {
      fail("prepare_wait did not register exactly one waiter");
    }

    // This is the interleaving under test: notify after prepare_wait has
    // published the waiter, but before that waiter enters commit_wait.
    notifier.notify_one();

    go_commit.store(true, std::memory_order_release);

    while(!done.load(std::memory_order_acquire)) {
      if(std::chrono::steady_clock::now() > deadline) {
        fail("commit_wait blocked despite notify_one between prepare_wait and commit_wait");
      }
      std::this_thread::yield();
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("waiter count was not cleared after the round");
    }
  }

  return 0;
}

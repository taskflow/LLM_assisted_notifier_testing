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
  constexpr int ROUNDS = 200;

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(1);

    std::atomic<bool> in_prepare_commit_window {false};
    std::atomic<bool> allow_commit {false};
    std::atomic<bool> done {false};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      // The waiter is now deliberately held in the protocol window after
      // prepare_wait has published the waiter count, but before commit_wait
      // samples the epoch and potentially blocks.
      in_prepare_commit_window.store(true, std::memory_order_release);

      while(!allow_commit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);
      done.store(true, std::memory_order_release);
    });

    auto prep_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while(!in_prepare_commit_window.load(std::memory_order_acquire)) {
      if(std::chrono::steady_clock::now() >= prep_deadline) {
        fail("waiter did not reach prepare_wait/commit_wait window");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // Interleave a notifier call exactly while the waiter is between
    // prepare_wait and commit_wait.  A correct implementation records this by
    // advancing the epoch, so the later commit_wait must not block.
    std::thread notifier_thread([&] {
      notifier.notify_one();
    });
    notifier_thread.join();

    allow_commit.store(true, std::memory_order_release);

    auto done_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while(!done.load(std::memory_order_acquire)) {
      if(std::chrono::steady_clock::now() >= done_deadline) {
        fail("commit_wait blocked after notify_one between prepare_wait and commit_wait");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("waiter count was not restored after commit_wait returned");
    }
  }

  return 0;
}

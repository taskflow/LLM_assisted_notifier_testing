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

  constexpr int ROUNDS = 1000;
  const auto test_deadline = std::chrono::steady_clock::now() + 24s;

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    if(std::chrono::steady_clock::now() >= test_deadline) {
      return 0;
    }

    tf::AtomicNotifier notifier(1);

    std::atomic<int> phase{0};
    std::atomic<bool> committed{false};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      // The waiter is now exactly in the two-phase window: prepare_wait has
      // published a waiter and recorded the epoch, but commit_wait has not run.
      phase.store(1, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);
      committed.store(true, std::memory_order_release);
    });

    const auto prepare_deadline = std::chrono::steady_clock::now() + 5s;
    while(phase.load(std::memory_order_acquire) != 1) {
      if(std::chrono::steady_clock::now() >= prepare_deadline) {
        fail("waiter did not reach prepare_wait/commit_wait window");
      }
      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 1) {
      fail("prepare_wait did not publish exactly one waiter");
    }

    // This notify is deliberately interleaved after prepare_wait and before
    // commit_wait.  A correct AtomicNotifier must advance the epoch so the
    // later commit_wait observes the notification and does not block.
    notifier.notify_one();

    phase.store(2, std::memory_order_release);

    const auto commit_deadline = std::chrono::steady_clock::now() + 5s;
    while(!committed.load(std::memory_order_acquire)) {
      if(std::chrono::steady_clock::now() >= commit_deadline) {
        fail("commit_wait blocked after notify_one in prepare/commit window");
      }
      std::this_thread::yield();
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("commit_wait returned without removing the waiter");
    }
  }

  return 0;
}

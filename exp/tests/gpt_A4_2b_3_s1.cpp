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
  using namespace std::chrono;

  constexpr int ROUNDS = 2000;
  constexpr auto SPIN_TIMEOUT = 200ms;
  constexpr auto COMMIT_TIMEOUT = 200ms;

  tf::AtomicNotifier notifier(1);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    std::atomic<bool> prepared {false};
    std::atomic<bool> may_commit {false};
    std::atomic<bool> committed {false};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      prepared.store(true, std::memory_order_release);

      while(!may_commit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);

      // In this AtomicNotifier implementation, commit_wait consumes the epoch
      // transition but does not decrement the waiter count.
      notifier.cancel_wait(0);

      committed.store(true, std::memory_order_release);
    });

    const auto prepare_deadline = steady_clock::now() + SPIN_TIMEOUT;
    while(!prepared.load(std::memory_order_acquire)) {
      if(steady_clock::now() > prepare_deadline) {
        waiter.detach();
        fail("waiter did not reach prepare_wait");
      }
      std::this_thread::yield();
    }

    // The waiter is now exactly in the window after prepare_wait and before
    // commit_wait.  Notify while may_commit is still false, forcing the
    // notification to happen before commit_wait is entered.
    notifier.notify_one();

    may_commit.store(true, std::memory_order_release);

    const auto commit_deadline = steady_clock::now() + COMMIT_TIMEOUT;
    while(!committed.load(std::memory_order_acquire)) {
      if(steady_clock::now() > commit_deadline) {
        waiter.detach();
        fail("commit_wait blocked despite notify_one between prepare_wait and commit_wait");
      }
      std::this_thread::yield();
    }

    waiter.join();
  }

  return 0;
}

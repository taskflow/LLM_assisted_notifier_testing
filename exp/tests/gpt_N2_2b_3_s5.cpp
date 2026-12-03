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
  constexpr auto ROUND_TIMEOUT = std::chrono::milliseconds(750);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<int> phase{0};
    std::atomic<bool> returned{false};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      phase.store(1, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
      }

      phase.store(3, std::memory_order_release);

      // The notify_one below is deliberately interleaved after prepare_wait
      // and before this commit_wait.  A correct notifier must consume the
      // pre-waiter notification by advancing the epoch, causing commit_wait
      // to return immediately instead of parking.
      notifier.commit_wait(0);

      returned.store(true, std::memory_order_release);
    });

    const auto start = clock::now();

    while(phase.load(std::memory_order_acquire) != 1) {
      if(clock::now() - start > ROUND_TIMEOUT) {
        fail("waiter did not reach prepare_wait window");
      }
      std::this_thread::yield();
    }

    // This is the targeted interleaving: notify while the waiter is between
    // prepare_wait and commit_wait.
    notifier.notify_one();

    phase.store(2, std::memory_order_release);

    while(phase.load(std::memory_order_acquire) != 3) {
      if(clock::now() - start > ROUND_TIMEOUT) {
        fail("waiter did not enter commit_wait after interleaved notify");
      }
      std::this_thread::yield();
    }

    while(!returned.load(std::memory_order_acquire)) {
      if(notifier.num_waiters() != 0) {
        fail("commit_wait parked after notify_one consumed a pre-waiter");
      }

      if(clock::now() - start > ROUND_TIMEOUT) {
        fail("commit_wait did not promptly return after pre-wait notification");
      }

      std::this_thread::yield();
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("waiter remained registered after returning from commit_wait");
    }
  }

  return 0;
}

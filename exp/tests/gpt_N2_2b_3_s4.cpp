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

  constexpr int ROUNDS = 5000;

  tf::NonblockingNotifier notifier(1);

  std::atomic<int> start_round{0};
  std::atomic<int> prepared_round{0};
  std::atomic<int> notified_round{0};
  std::atomic<int> done_round{0};

  std::thread waiter([&] {
    for(int r = 1; r <= ROUNDS; ++r) {
      while(start_round.load(std::memory_order_acquire) < r) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(0);

      // The main thread will call notify_one only after observing this store.
      // Therefore notify_one is interleaved in the window after prepare_wait
      // has completed and before this thread is allowed to enter commit_wait.
      prepared_round.store(r, std::memory_order_release);

      while(notified_round.load(std::memory_order_acquire) < r) {
        std::this_thread::yield();
      }

      // A correct notifier must notice that this pre-waiter was already
      // notified and return without parking.
      notifier.commit_wait(0);

      done_round.store(r, std::memory_order_release);
    }
  });

  auto wait_for_at_least = [](std::atomic<int>& value, int target, const char* why) {
    const auto deadline = clock::now() + std::chrono::seconds(2);
    while(value.load(std::memory_order_acquire) < target) {
      if(clock::now() > deadline) {
        fail(why);
      }
      std::this_thread::yield();
    }
  };

  for(int r = 1; r <= ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    start_round.store(r, std::memory_order_release);

    wait_for_at_least(
      prepared_round,
      r,
      "waiter did not reach the post-prepare/pre-commit window"
    );

    // This is the targeted interleaving: notify while the waiter is in the
    // prepared-but-not-yet-committed state.
    notifier.notify_one();

    notified_round.store(r, std::memory_order_release);

    wait_for_at_least(
      done_round,
      r,
      "commit_wait parked or failed to return after notify_one during pre-wait"
    );

    if(notifier.num_waiters() != 0) {
      fail("notifier reports a committed waiter after pre-wait notification");
    }
  }

  waiter.join();
  return 0;
}

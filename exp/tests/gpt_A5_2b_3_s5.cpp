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

  constexpr int MAX_ROUNDS = 200000;
  constexpr auto MAX_RUNTIME = std::chrono::seconds(22);
  constexpr auto PER_STEP_TIMEOUT = std::chrono::seconds(2);

  tf::AtomicNotifier notifier(1);

  std::atomic<int> start_round{0};
  std::atomic<int> prepared_round{0};
  std::atomic<int> notified_round{0};
  std::atomic<int> committed_round{0};
  std::atomic<bool> stop{false};

  const auto begin = clock::now();

  std::thread waiter([&] {
    for(int r = 1; !stop.load(std::memory_order_acquire); ++r) {
      while(start_round.load(std::memory_order_acquire) < r) {
        if(stop.load(std::memory_order_acquire)) {
          return;
        }
        std::this_thread::yield();
      }

      notifier.prepare_wait(0);

      prepared_round.store(r, std::memory_order_release);

      while(notified_round.load(std::memory_order_acquire) < r) {
        if(stop.load(std::memory_order_acquire)) {
          return;
        }
        std::this_thread::yield();
      }

      // The notifier call has already happened in the prepare/commit window.
      // A correct AtomicNotifier must observe the epoch change and return
      // immediately rather than sleeping forever on the old state.
      notifier.commit_wait(0);

      if(notifier.num_waiters() != 0) {
        fail("commit_wait returned but left a waiter registered");
      }

      committed_round.store(r, std::memory_order_release);
    }
  });

  auto wait_until_at_least = [&](std::atomic<int>& value, int target, const char* what) {
    const auto deadline = clock::now() + PER_STEP_TIMEOUT;
    while(value.load(std::memory_order_acquire) < target) {
      if(clock::now() >= deadline) {
        fail(what);
      }
      std::this_thread::yield();
    }
  };

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(clock::now() - begin >= MAX_RUNTIME) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    start_round.store(r, std::memory_order_release);

    wait_until_at_least(
      prepared_round,
      r,
      "waiter did not reach prepare_wait"
    );

    if(notifier.num_waiters() != 1) {
      fail("prepare_wait did not register exactly one waiter");
    }

    // This is the targeted interleaving:
    //   waiter: prepare_wait completed
    //   main:   notify while waiter is not yet in commit_wait
    //   waiter: commit_wait after notification
    if((r & 1) == 0) {
      notifier.notify_one();
    }
    else {
      notifier.notify_all();
    }

    notified_round.store(r, std::memory_order_release);

    wait_until_at_least(
      committed_round,
      r,
      "commit_wait did not return after notification in prepare/commit window"
    );

    if(notifier.num_waiters() != 0) {
      fail("waiter count was nonzero after completed round");
    }
  }

  stop.store(true, std::memory_order_release);
  start_round.store(MAX_ROUNDS + 1, std::memory_order_release);
  notified_round.store(MAX_ROUNDS + 1, std::memory_order_release);

  waiter.join();
  return 0;
}

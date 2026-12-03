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

  constexpr int ROUNDS = 500;
  constexpr auto PER_ROUND_TIMEOUT = milliseconds(500);
  constexpr auto TOTAL_TIMEOUT = seconds(20);

  tf::NonblockingNotifier notifier(1);

  std::atomic<int> start_round{0};
  std::atomic<int> in_prepare_commit_window{0};
  std::atomic<int> proceed_to_commit{0};
  std::atomic<int> finished_round{0};

  std::atomic<bool> predicate{false};

  const auto test_begin = steady_clock::now();

  std::thread waiter([&] {
    for(int r = 1; r <= ROUNDS; ++r) {
      while(start_round.load(std::memory_order_acquire) != r) {
        std::this_thread::yield();
      }

      // The predicate is deliberately false while entering the two-phase wait.
      predicate.store(false, std::memory_order_relaxed);

      // Phase 1: publish pre-wait state.
      notifier.prepare_wait(0);

      // This is the protocol's required re-check between prepare_wait and
      // commit_wait.  It must still be false here; the main thread will set it
      // and notify only after this point, but before commit_wait is called.
      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        fail("predicate became true before the targeted prepare/commit window");
      }

      // Tell the notifier thread that we are exactly in the window after
      // prepare_wait and after the predicate re-check, but before commit_wait.
      in_prepare_commit_window.store(r, std::memory_order_release);

      while(proceed_to_commit.load(std::memory_order_acquire) != r) {
        std::this_thread::yield();
      }

      // Phase 2: this must not park.  The notify_one call has already consumed
      // this pre-waiter by advancing the epoch, so commit_wait should observe
      // that this waiter was already notified and return immediately.
      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_acquire)) {
        fail("commit_wait returned but predicate was not visible");
      }

      finished_round.store(r, std::memory_order_release);
    }
  });

  for(int r = 1; r <= ROUNDS; ++r) {
    if(steady_clock::now() - test_begin > TOTAL_TIMEOUT) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    start_round.store(r, std::memory_order_release);

    const auto window_deadline = steady_clock::now() + PER_ROUND_TIMEOUT;
    while(in_prepare_commit_window.load(std::memory_order_acquire) != r) {
      if(steady_clock::now() > window_deadline) {
        fail("waiter did not reach prepare_wait/commit_wait window");
      }
      std::this_thread::yield();
    }

    // Interleave the notifier call in the targeted window: the waiter has
    // prepared and re-checked false, but has not yet called commit_wait.
    predicate.store(true, std::memory_order_release);
    notifier.notify_one();

    proceed_to_commit.store(r, std::memory_order_release);

    const auto finish_deadline = steady_clock::now() + PER_ROUND_TIMEOUT;
    while(finished_round.load(std::memory_order_acquire) != r) {
      if(steady_clock::now() > finish_deadline) {
        fail("lost wake-up: commit_wait parked despite notify_one during pre-wait");
      }
      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier reports a committed waiter after pre-wait notification");
    }
  }

  // If we stopped early due to the total-time bound, let the worker finish only
  // if it has already completed all requested rounds.  Otherwise this test has
  // done enough bounded work and should return success without risking a hang.
  int done = finished_round.load(std::memory_order_acquire);
  if(done < ROUNDS) {
    for(int r = done + 1; r <= ROUNDS; ++r) {
      start_round.store(r, std::memory_order_release);

      const auto window_deadline = steady_clock::now() + PER_ROUND_TIMEOUT;
      while(in_prepare_commit_window.load(std::memory_order_acquire) != r) {
        if(steady_clock::now() > window_deadline) {
          fail("waiter did not reach cleanup prepare_wait/commit_wait window");
        }
        std::this_thread::yield();
      }

      predicate.store(true, std::memory_order_release);
      notifier.notify_one();
      proceed_to_commit.store(r, std::memory_order_release);

      const auto finish_deadline = steady_clock::now() + PER_ROUND_TIMEOUT;
      while(finished_round.load(std::memory_order_acquire) != r) {
        if(steady_clock::now() > finish_deadline) {
          fail("lost wake-up during cleanup round");
        }
        std::this_thread::yield();
      }
    }
  }

  waiter.join();

  if(notifier.num_waiters() != 0) {
    fail("notifier has waiters at end of test");
  }

  return 0;
}

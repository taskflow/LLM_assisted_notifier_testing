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

namespace {

using Clock = std::chrono::steady_clock;

void run_round(int round) {
  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  tf::AtomicNotifier notifier(1);

  std::atomic<bool> predicate {false};

  // stage:
  //   0: waiter not yet in the prepared window
  //   1: waiter has called prepare_wait and has checked predicate == false
  //      This is intentionally stored/loaded relaxed before notify_one, so the
  //      test does not create a release/acquire edge that publishes _state.
  //   2: notifier has run; waiter may enter commit_wait
  //   3: waiter returned from commit_wait
  std::atomic<int> stage {0};

  std::thread waiter([&] {
    notifier.prepare_wait(0);

    // The user's second predicate check in the documented protocol.
    if(predicate.load(std::memory_order_acquire)) {
      notifier.cancel_wait(0);
      fail("predicate became true before the targeted prepare/commit window");
    }

    // Deliberately relaxed: this coordinates the test without giving the
    // notifier an acquire edge that would make the waiter's relaxed _state
    // update visible.
    stage.store(1, std::memory_order_relaxed);

    // This acquire pairs only with stage=2, which is written after notify_one.
    // It must not help notify_one observe the prepared waiter.
    while(stage.load(std::memory_order_acquire) != 2) {
      std::this_thread::yield();
    }

    // notify_one has already happened.  A correct notifier must have either
    // observed the prepared waiter and advanced the epoch, or the waiter must
    // have observed the predicate before reaching this point.
    notifier.commit_wait(0);

    if(!predicate.load(std::memory_order_acquire)) {
      fail("commit_wait returned before the notifying predicate was visible");
    }

    stage.store(3, std::memory_order_release);
  });

  const auto prepare_deadline = Clock::now() + std::chrono::seconds(5);

  // Deliberately relaxed: do not synchronize with the waiter's prepare_wait.
  while(stage.load(std::memory_order_relaxed) != 1) {
    if(Clock::now() > prepare_deadline) {
      fail("waiter did not reach the prepare_wait/commit_wait window");
    }
    std::this_thread::yield();
  }

  // Do NOT check notifier.num_waiters() here.  Doing so waits until the waiter
  // count is visible and destroys the race this test is trying to expose.

  predicate.store(true, std::memory_order_release);
  notifier.notify_one();

  // This release is after notify_one, so it cannot help notify_one see the
  // waiter.  It only lets the waiter proceed to commit_wait and ensures the
  // predicate store is visible for the post-commit verification.
  stage.store(2, std::memory_order_release);

  const auto commit_deadline = Clock::now() + std::chrono::seconds(5);

  while(stage.load(std::memory_order_acquire) != 3) {
    if(Clock::now() > commit_deadline) {
      fail("commit_wait blocked after notify_one raced with prepare_wait");
    }
    std::this_thread::yield();
  }

  waiter.join();

  if(notifier.num_waiters() != 0) {
    fail("commit_wait returned without clearing the waiter count");
  }
}

}  // namespace

int main() {
  const auto start = Clock::now();
  const auto stop_starting_rounds = start + std::chrono::seconds(22);

  for(int round = 1; round <= 100000; ++round) {
    if(Clock::now() >= stop_starting_rounds) {
      break;
    }
    run_round(round);
  }

  return 0;
}

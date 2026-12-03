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
  //   2: notifier has run; waiter may now enter commit_wait
  //   3: waiter returned from commit_wait
  std::atomic<int> stage {0};

  std::thread waiter([&] {
    notifier.prepare_wait(0);

    // This is the user's second predicate check in the documented protocol.
    // Main will not notify until this check has completed and stage is 1.
    if(predicate.load(std::memory_order_acquire)) {
      notifier.cancel_wait(0);
      fail("predicate became true before the prepare/commit window");
    }

    stage.store(1, std::memory_order_release);

    while(stage.load(std::memory_order_acquire) != 2) {
      std::this_thread::yield();
    }

    // The notify_one call has already happened.  A correct implementation must
    // observe the epoch change and must not block waiting for a future notify.
    notifier.commit_wait(0);

    if(!predicate.load(std::memory_order_acquire)) {
      fail("commit_wait returned before the notifying predicate was visible");
    }

    stage.store(3, std::memory_order_release);
  });

  const auto prepare_deadline = Clock::now() + std::chrono::seconds(5);

  while(stage.load(std::memory_order_acquire) != 1) {
    if(Clock::now() > prepare_deadline) {
      fail("waiter did not reach the prepare_wait/commit_wait window");
    }
    std::this_thread::yield();
  }

  if(notifier.num_waiters() != 1) {
    fail("prepare_wait did not publish exactly one waiter");
  }

  // This is the targeted interleaving: notify after prepare_wait and after the
  // second predicate check, but before commit_wait is allowed to execute.
  predicate.store(true, std::memory_order_release);
  notifier.notify_one();

  stage.store(2, std::memory_order_release);

  const auto commit_deadline = Clock::now() + std::chrono::seconds(5);

  while(stage.load(std::memory_order_acquire) != 3) {
    if(Clock::now() > commit_deadline) {
      fail("commit_wait blocked after notify_one in the prepare/commit window");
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
  const auto stop_starting_rounds = start + std::chrono::seconds(19);

  for(int round = 1; round <= 2000; ++round) {
    if(Clock::now() >= stop_starting_rounds) {
      break;
    }
    run_round(round);
  }

  return 0;
}

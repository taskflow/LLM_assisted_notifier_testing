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

  constexpr int ROUNDS = 100;
  constexpr auto SYNC_TIMEOUT = seconds(5);
  constexpr auto COMMIT_TIMEOUT = seconds(2);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate{false};
    std::atomic<bool> checked_after_prepare{false};
    std::atomic<bool> allow_commit{false};
    std::atomic<bool> done{false};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      // This is the required second predicate check in the two-phase protocol.
      // Main will not notify until this check has definitely completed, placing
      // notify_one exactly in the prepare_wait -> commit_wait window.
      bool saw_work = predicate.load(std::memory_order_acquire);
      if(saw_work) {
        fail("waiter saw predicate before the orchestrated notifier call");
      }

      checked_after_prepare.store(true, std::memory_order_release);
      checked_after_prepare.notify_one();

      while(!allow_commit.load(std::memory_order_acquire)) {
        allow_commit.wait(false, std::memory_order_relaxed);
      }

      // Since the notifier ran after the predicate re-check but before this
      // commit, a correct implementation must treat this wait as already
      // notified and return without parking indefinitely.
      notifier.commit_wait(0);

      done.store(true, std::memory_order_release);
      done.notify_one();
    });

    auto sync_deadline = steady_clock::now() + SYNC_TIMEOUT;
    while(!checked_after_prepare.load(std::memory_order_acquire)) {
      if(steady_clock::now() > sync_deadline) {
        fail("waiter did not reach the prepare_wait-to-commit_wait window");
      }
      checked_after_prepare.wait(false, std::memory_order_relaxed);
    }

    predicate.store(true, std::memory_order_release);
    notifier.notify_one();

    allow_commit.store(true, std::memory_order_release);
    allow_commit.notify_one();

    auto commit_deadline = steady_clock::now() + COMMIT_TIMEOUT;
    while(!done.load(std::memory_order_acquire)) {
      if(steady_clock::now() > commit_deadline) {
        fail("commit_wait did not return after notify_one consumed a pre-waiter");
      }
      done.wait(false, std::memory_order_relaxed);
    }

    waiter.join();

    if(!predicate.load(std::memory_order_acquire)) {
      fail("predicate was unexpectedly false after notification");
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier retained a committed waiter after completed pre-wait notification");
    }
  }

  return 0;
}

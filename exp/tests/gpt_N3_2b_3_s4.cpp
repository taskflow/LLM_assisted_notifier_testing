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

template <typename Pred>
bool wait_until_or_timeout(Pred&& pred, std::chrono::steady_clock::time_point deadline) {
  unsigned spins = 0;
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    if((++spins & 0xffu) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

}  // namespace

int main() {
  using namespace std::chrono_literals;

  constexpr int ROUNDS = 1000;

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};
    std::atomic<int> stage {0};
    std::atomic<bool> done {false};

    std::thread waiter([&] {
      // Initial optimistic check must fail.
      if(predicate.load(std::memory_order_acquire)) {
        fail("predicate unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);

      // Tell the main thread that this waiter is now in the pre-waiting stage.
      stage.store(1, std::memory_order_release);

      // Wait until main explicitly lets us perform the second predicate check.
      while(stage.load(std::memory_order_acquire) < 2) {
        std::this_thread::yield();
      }

      // This is the required second predicate check after prepare_wait.
      // Main has not notified yet, so a correct test setup requires this to be false.
      if(predicate.load(std::memory_order_acquire)) {
        fail("predicate became true before the controlled notifier interleaving");
      }

      // Publish that the re-check has completed and that the next operation would
      // be commit_wait.  Main will notify exactly in this window.
      stage.store(3, std::memory_order_release);

      while(stage.load(std::memory_order_acquire) < 4) {
        std::this_thread::yield();
      }

      // The notify_one call has already happened while this waiter was still a
      // pre-waiter.  A correct notifier must make this commit return immediately
      // via the already-notified/epoch path rather than parking forever.
      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_acquire)) {
        fail("commit_wait returned but the notifying predicate is not visible");
      }

      done.store(true, std::memory_order_release);
    });

    auto deadline = std::chrono::steady_clock::now() + 5s;

    if(!wait_until_or_timeout([&] {
      return stage.load(std::memory_order_acquire) >= 1;
    }, deadline)) {
      fail("waiter did not reach prepare_wait/pre-wait stage");
    }

    // Permit the waiter to perform its post-prepare predicate check while the
    // predicate is still false.
    stage.store(2, std::memory_order_release);

    if(!wait_until_or_timeout([&] {
      return stage.load(std::memory_order_acquire) >= 3;
    }, deadline)) {
      fail("waiter did not reach the window before commit_wait");
    }

    // This is the targeted interleaving: update the predicate and notify while
    // the waiter is between prepare_wait and commit_wait.
    predicate.store(true, std::memory_order_release);
    notifier.notify_one();

    // Now allow the waiter to enter commit_wait.  It must observe that it has
    // already been notified and return without becoming a parked waiter.
    stage.store(4, std::memory_order_release);

    if(!wait_until_or_timeout([&] {
      return done.load(std::memory_order_acquire);
    }, deadline)) {
      fail("lost wakeup: commit_wait did not return after notify_one during pre-wait");
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("notifier reports a committed waiter after the pre-wait notification path");
    }
  }

  return 0;
}

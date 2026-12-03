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

template <typename Pred>
static bool wait_until_deadline(Pred pred, std::chrono::steady_clock::time_point deadline) {
  int spins = 0;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return pred();
    }
    if ((++spins & 1023) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

int main() {
  tf::NonblockingNotifier notifier(1);

  constexpr int MAX_ROUNDS = 1000;
  const auto test_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);

  for (int round = 0; round < MAX_ROUNDS; ++round) {
    if (std::chrono::steady_clock::now() >= test_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    std::atomic<bool> predicate{false};
    std::atomic<int> phase{0};
    std::atomic<bool> entered_commit{false};
    std::atomic<bool> done{false};

    std::thread waiter([&] {
      if (predicate.load(std::memory_order_acquire)) {
        fail("predicate unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);

      // This is the required user-side recheck.  It must happen before the
      // notifier thread sets the predicate, so the subsequent commit_wait is
      // a legitimate path through the two-phase protocol.
      if (predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        fail("predicate unexpectedly true during pre-commit recheck");
      }

      // Hold the waiter in the exact window after prepare_wait/recheck and
      // before commit_wait.  The main thread will set the predicate and call
      // notify_one while we are stopped here.
      phase.store(1, std::memory_order_release);

      while (phase.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
      }

      entered_commit.store(true, std::memory_order_release);
      notifier.commit_wait(0);

      if (!predicate.load(std::memory_order_acquire)) {
        fail("commit_wait returned but notified predicate was not visible");
      }

      done.store(true, std::memory_order_release);
    });

    if (!wait_until_deadline(
          [&] { return phase.load(std::memory_order_acquire) == 1; },
          std::chrono::steady_clock::now() + std::chrono::seconds(5))) {
      fail("waiter did not reach the prepare_wait-to-commit_wait window");
    }

    // Interleave the notifier call during the targeted window.
    predicate.store(true, std::memory_order_release);
    notifier.notify_one();

    // Now let the waiter enter commit_wait.  Because notify_one observed the
    // prewaiter, a correct implementation advances the epoch and commit_wait
    // must return without parking.
    phase.store(2, std::memory_order_release);

    if (!wait_until_deadline(
          [&] { return entered_commit.load(std::memory_order_acquire); },
          std::chrono::steady_clock::now() + std::chrono::seconds(5))) {
      fail("waiter did not enter commit_wait after notifier interleaving");
    }

    if (!wait_until_deadline(
          [&] { return done.load(std::memory_order_acquire); },
          std::chrono::steady_clock::now() + std::chrono::seconds(10))) {

      const size_t parked = notifier.num_waiters();

      // Try to release a wrongly parked waiter so the diagnostic path itself
      // does not leave a live thread behind.
      notifier.notify_all();

      if (wait_until_deadline(
            [&] { return done.load(std::memory_order_acquire); },
            std::chrono::steady_clock::now() + std::chrono::seconds(2))) {
        waiter.join();
        if (parked != 0) {
          fail("notify_one during pre-commit window was lost; commit_wait parked");
        }
        fail("commit_wait did not return promptly after pre-commit notification");
      }

      fail("waiter remained blocked after notify_one during pre-commit window");
    }

    waiter.join();

    if (notifier.num_waiters() != 0) {
      fail("notifier reports a committed waiter after commit_wait returned");
    }
  }

  return 0;
}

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
bool spin_until(Pred&& pred, std::chrono::steady_clock::time_point deadline) {
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

}  // namespace

int main() {
  using namespace std::chrono;

  constexpr int ROUNDS = 128;

  // Do not start a new round too late: a failing round has its own bounded
  // waits below, and this keeps the whole test below the requested limit.
  const auto test_start = steady_clock::now();
  const auto latest_round_start = test_start + seconds(6);

  for (int round = 0; round < ROUNDS; ++round) {
    if (steady_clock::now() >= latest_round_start) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate{false};
    std::atomic<bool> prepared{false};
    std::atomic<bool> release_to_commit{false};
    std::atomic<bool> entering_commit{false};
    std::atomic<bool> done{false};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      // Tell the main thread that the pre-waiter has been published.  The
      // notify_one call below is intentionally made after this store and before
      // commit_wait is allowed to run.
      prepared.store(true, std::memory_order_release);

      while (!release_to_commit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      // Re-check the user predicate in the prepare/commit window.  It remains
      // false so this thread proceeds to commit_wait, while the notify_one that
      // happened during the pre-wait window must still be consumed by
      // commit_wait rather than being lost.
      if (predicate.load(std::memory_order_acquire)) {
        fail("predicate unexpectedly changed");
      }

      entering_commit.store(true, std::memory_order_release);
      notifier.commit_wait(0);
      done.store(true, std::memory_order_release);
    });

    if (!spin_until(
          [&] { return prepared.load(std::memory_order_acquire); },
          steady_clock::now() + seconds(5))) {
      fail("waiter did not reach prepare_wait");
    }

    // This is the targeted interleaving: notify while the waiter is between
    // prepare_wait and commit_wait.
    notifier.notify_one();

    release_to_commit.store(true, std::memory_order_release);

    if (!spin_until(
          [&] { return entering_commit.load(std::memory_order_acquire); },
          steady_clock::now() + seconds(5))) {
      fail("waiter did not enter commit_wait after release");
    }

    if (!spin_until(
          [&] { return done.load(std::memory_order_acquire); },
          steady_clock::now() + seconds(5))) {
      // If a second notification frees it, the first notification in the
      // prepare/commit window was lost.
      notifier.notify_all();

      if (spin_until(
            [&] { return done.load(std::memory_order_acquire); },
            steady_clock::now() + seconds(2))) {
        waiter.join();
        fail("commit_wait parked despite prior notify_one during pre-wait");
      }

      fail("commit_wait did not return after notify_one during pre-wait");
    }

    waiter.join();

    if (notifier.num_waiters() != 0) {
      fail("notifier retained a waiter after consumed pre-wait notification");
    }
  }

  return 0;
}

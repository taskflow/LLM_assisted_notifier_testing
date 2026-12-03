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

using clock_type = std::chrono::steady_clock;

bool wait_until_eq(
  std::atomic<int>& value,
  int target,
  clock_type::time_point deadline
) {
  int spins = 0;
  while (value.load(std::memory_order_acquire) != target) {
    if (clock_type::now() >= deadline) {
      return false;
    }
    if ((++spins & 255) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

bool wait_until_waiters(
  tf::NonblockingNotifier& notifier,
  std::size_t target,
  clock_type::time_point deadline
) {
  int spins = 0;
  while (notifier.num_waiters() != target) {
    if (clock_type::now() >= deadline) {
      return false;
    }
    if ((++spins & 255) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

void small_delay() {
  for (int i = 0; i < 2048; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if ((i & 63) == 0) {
      std::this_thread::yield();
    }
  }
}

}  // namespace

int main() {
  constexpr int MAX_ROUNDS = 100000;
  const auto test_deadline = clock_type::now() + std::chrono::seconds(22);

  for (int round = 1; round <= MAX_ROUNDS; ++round) {
    if (clock_type::now() >= test_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    // The missed scenario in the original test is an ordered pre-wait ticket
    // handoff where an earlier pre-waiter cancels while a later pre-waiter is
    // already trying to commit.  A correct implementation must advance the
    // epoch on cancellation so the later ticket can proceed into the committed
    // waiter stack.  The buggy implementation leaves the later waiter spinning
    // in commit_wait forever.
    tf::NonblockingNotifier notifier(2);

    std::atomic<int> first_prepared{0};
    std::atomic<int> second_prepared{0};
    std::atomic<int> second_entered_commit{0};
    std::atomic<int> first_cancelled{0};
    std::atomic<int> second_done{0};

    std::atomic<int> allow_second_commit{0};
    std::atomic<int> allow_first_cancel{0};
    std::atomic<int> wake_predicate{0};

    std::thread first([&] {
      // Ticket 0.
      notifier.prepare_wait(0);
      first_prepared.store(1, std::memory_order_release);

      while (allow_first_cancel.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
      }

      // This waiter represents a thread that found local work after preparing,
      // so it correctly cancels instead of committing.
      notifier.cancel_wait(0);
      first_cancelled.store(1, std::memory_order_release);
    });

    std::thread second([&] {
      // Ensure ticket ordering: waiter 0 must prepare first, waiter 1 second.
      while (first_prepared.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
      }

      // Ticket 1.
      notifier.prepare_wait(1);
      second_prepared.store(1, std::memory_order_release);

      while (allow_second_commit.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
      }

      // This waiter rechecked its predicate and found it false, so it must
      // commit.  It should wait only until the main thread later notifies it.
      second_entered_commit.store(1, std::memory_order_release);
      notifier.commit_wait(1);

      if (wake_predicate.load(std::memory_order_acquire) == 0) {
        fail("commit_wait returned before notification");
      }

      second_done.store(1, std::memory_order_release);
    });

    auto setup_deadline = clock_type::now() + std::chrono::seconds(2);

    if (!wait_until_eq(first_prepared, 1, setup_deadline)) {
      fail("first waiter did not enter pre-wait");
    }

    if (!wait_until_eq(second_prepared, 1, setup_deadline)) {
      fail("second waiter did not enter pre-wait");
    }

    // Let the later ticket enter commit_wait first.  It should be blocked only
    // until ticket 0 decides its fate.
    allow_second_commit.store(1, std::memory_order_release);

    if (!wait_until_eq(second_entered_commit, 1, setup_deadline)) {
      fail("second waiter did not enter commit_wait");
    }

    small_delay();

    // Now cancel ticket 0.  Correct behavior: this advances the epoch, allowing
    // ticket 1 to finish commit_wait's ordering phase and become a committed
    // parked waiter.
    allow_first_cancel.store(1, std::memory_order_release);

    if (!wait_until_eq(first_cancelled, 1, setup_deadline)) {
      fail("first waiter did not complete cancel_wait");
    }

    auto park_deadline = clock_type::now() + std::chrono::milliseconds(750);

    if (!wait_until_waiters(notifier, 1, park_deadline)) {
      fail("cancelling an earlier pre-wait ticket did not release the later commit_wait ticket");
    }

    // Cleanly release the committed waiter.
    wake_predicate.store(1, std::memory_order_release);
    notifier.notify_all();

    auto done_deadline = clock_type::now() + std::chrono::seconds(2);

    if (!wait_until_eq(second_done, 1, done_deadline)) {
      fail("committed waiter did not wake after notify_all");
    }

    first.join();
    second.join();

    if (notifier.num_waiters() != 0) {
      fail("waiter remained registered after cleanup");
    }
  }

  return 0;
}

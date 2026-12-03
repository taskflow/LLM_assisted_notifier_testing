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
  const std::atomic<int>& value,
  int expected,
  clock_type::time_point deadline
) {
  while(value.load(std::memory_order_acquire) != expected) {
    if(clock_type::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

bool wait_until_true(
  const std::atomic<bool>& value,
  clock_type::time_point deadline
) {
  while(!value.load(std::memory_order_acquire)) {
    if(clock_type::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

}  // namespace

int main() {
  using namespace std::chrono_literals;

  constexpr int ROUNDS = 256;
  constexpr int PHASE_START = 0;
  constexpr int PHASE_PREPARED = 1;
  constexpr int PHASE_MAY_COMMIT = 2;

  const auto test_start = clock_type::now();

  for(int round = 1; round <= ROUNDS; ++round) {
    // Keep enough time for this round's bounded waits.
    if(clock_type::now() - test_start > 12s) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(1);

    std::atomic<int> phase{PHASE_START};
    std::atomic<bool> predicate{false};
    std::atomic<bool> done{false};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      // The waiter is now deliberately held in the window after prepare_wait
      // and before commit_wait.  The main thread will notify during this window.
      phase.store(PHASE_PREPARED, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) != PHASE_MAY_COMMIT) {
        std::this_thread::yield();
      }

      if(!predicate.load(std::memory_order_acquire)) {
        fail("predicate update was not visible after the prepare/notify handoff");
      }

      // Since notify_one ran after prepare_wait and before this commit_wait,
      // commit_wait must observe the epoch change and return without blocking.
      notifier.commit_wait(0);

      done.store(true, std::memory_order_release);
    });

    if(!wait_until_eq(phase, PHASE_PREPARED, clock_type::now() + 5s)) {
      fail("waiter did not complete prepare_wait");
    }

    if(notifier.num_waiters() != 1) {
      fail("prepare_wait did not publish exactly one waiter");
    }

    // This is the targeted interleaving: notify while the waiter is between
    // prepare_wait and commit_wait.
    predicate.store(true, std::memory_order_release);
    notifier.notify_one();

    phase.store(PHASE_MAY_COMMIT, std::memory_order_release);

    if(!wait_until_true(done, clock_type::now() + 5s)) {
      fail("commit_wait blocked after notify_one occurred between prepare_wait and commit_wait");
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("waiter count was not cleared after commit_wait returned");
    }
  }

  return 0;
}

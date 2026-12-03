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

using Clock = std::chrono::steady_clock;

static bool wait_for_phase(
  std::atomic<int>& phase,
  int target,
  Clock::duration timeout
) {
  const auto deadline = Clock::now() + timeout;

  while(phase.load(std::memory_order_acquire) < target) {
    if(Clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }

  return true;
}

static void run_one_round(int round, Clock::duration timeout) {

  // Use two waiter slots so notify_n(1) exercises the notify_one path.
  tf::AtomicNotifier notifier(2);

  // This models the normal protocol:
  //
  //   waiter:   prepare_wait
  //   waiter:   re-check predicate and observe false
  //   notifier: predicate = true; notify_*
  //   waiter:   commit_wait
  //
  // The notification is deliberately interleaved after prepare_wait and after
  // the predicate re-check, but before commit_wait.
  std::atomic<bool> predicate {false};
  std::atomic<int> phase {0};

  std::thread waiter([&] {
    notifier.prepare_wait(0);

    if(predicate.load(std::memory_order_acquire)) {
      notifier.cancel_wait(0);
      fail("predicate became true before the intended prepare/commit window");
    }

    // Phase 1: prepare_wait has completed and the predicate was re-checked as
    // false. The waiter is now parked immediately before commit_wait.
    phase.store(1, std::memory_order_release);

    while(phase.load(std::memory_order_acquire) < 2) {
      std::this_thread::yield();
    }

    notifier.commit_wait(0);

    if(!predicate.load(std::memory_order_acquire)) {
      fail("commit_wait returned before the notifying predicate store was visible");
    }

    phase.store(3, std::memory_order_release);
  });

  if(!wait_for_phase(phase, 1, timeout)) {
    fail("waiter did not reach the prepare_wait-to-commit_wait window");
  }

  if(notifier.num_waiters() != 1) {
    fail("prepare_wait did not publish exactly one waiter");
  }

  predicate.store(true, std::memory_order_release);

  switch(round % 4) {
    case 0:
      notifier.notify_one();
      break;
    case 1:
      notifier.notify_all();
      break;
    case 2:
      notifier.notify_n(1);
      break;
    default:
      notifier.notify_n(2);
      break;
  }

  if(notifier.num_waiters() != 1) {
    fail("notify changed the waiter count before commit_wait");
  }

  // Let the waiter cross the targeted transition. Since the notification
  // already happened while the waiter was between prepare_wait and commit_wait,
  // commit_wait must observe the epoch change and return without blocking.
  phase.store(2, std::memory_order_release);

  if(!wait_for_phase(phase, 3, timeout)) {
    fail("commit_wait blocked after notify during prepare_wait/commit_wait window");
  }

  waiter.join();

  if(notifier.num_waiters() != 0) {
    fail("commit_wait returned without removing the waiter");
  }
}

int main() {

  const auto timeout = std::chrono::seconds(8);
  const auto overall_deadline = Clock::now() + std::chrono::seconds(23);
  constexpr int MAX_ROUNDS = 200;

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(Clock::now() + std::chrono::seconds(17) > overall_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    run_one_round(round, timeout);
  }

  return 0;
}

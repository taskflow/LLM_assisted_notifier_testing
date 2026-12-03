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

bool wait_until_phase_at_least(
  std::atomic<int>& phase,
  int target,
  Clock::time_point deadline
) {
  while(Clock::now() < deadline) {
    if(phase.load(std::memory_order_acquire) >= target) {
      return true;
    }
    std::this_thread::yield();
  }
  return phase.load(std::memory_order_acquire) >= target;
}

}  // namespace

int main() {

  constexpr int ROUNDS = 2000;
  const auto global_deadline = Clock::now() + std::chrono::seconds(22);

  for(int round = 1; round <= ROUNDS; ++round) {

    if(Clock::now() >= global_deadline) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};
    std::atomic<bool> abort_round {false};

    // phase:
    //   0 = waiter thread not yet in the target window
    //   1 = waiter has called prepare_wait and rechecked predicate as false
    //       and is stopped immediately before commit_wait
    //   2 = main has notified during the prepare/commit window; waiter may commit
    //   3 = waiter is about to enter commit_wait
    //   4 = waiter returned from commit_wait or cancelled during cleanup
    std::atomic<int> phase {0};

    std::thread waiter([&] {
      if(abort_round.load(std::memory_order_acquire)) {
        phase.store(4, std::memory_order_release);
        return;
      }

      if(predicate.load(std::memory_order_acquire)) {
        phase.store(4, std::memory_order_release);
        return;
      }

      notifier.prepare_wait(0);

      if(abort_round.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        phase.store(4, std::memory_order_release);
        return;
      }

      // This is the required second predicate check after prepare_wait.
      // It must be false here.  The notifier call below will set it true
      // after this point but before commit_wait.
      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        phase.store(4, std::memory_order_release);
        return;
      }

      phase.store(1, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) < 2) {
        if(abort_round.load(std::memory_order_acquire)) {
          notifier.cancel_wait(0);
          phase.store(4, std::memory_order_release);
          return;
        }
        std::this_thread::yield();
      }

      if(abort_round.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        phase.store(4, std::memory_order_release);
        return;
      }

      phase.store(3, std::memory_order_release);
      notifier.commit_wait(0);
      phase.store(4, std::memory_order_release);
    });

    const auto prep_deadline = Clock::now() + std::chrono::seconds(5);
    if(!wait_until_phase_at_least(phase, 1, prep_deadline)) {
      abort_round.store(true, std::memory_order_release);
      waiter.join();
      return 0;
    }

    // Interleave the notifying side exactly in the window after prepare_wait
    // and the required predicate recheck, but before commit_wait.
    predicate.store(true, std::memory_order_release);
    notifier.notify_one();

    phase.store(2, std::memory_order_release);

    const auto commit_deadline = Clock::now() + std::chrono::seconds(5);

    while(Clock::now() < commit_deadline) {
      if(phase.load(std::memory_order_acquire) == 4) {
        break;
      }

      if(notifier.num_waiters() != 0) {
        notifier.notify_all();
        fail("commit_wait parked after notify_one was issued during the prepare/commit window");
      }

      std::this_thread::yield();
    }

    if(phase.load(std::memory_order_acquire) != 4) {
      int p = phase.load(std::memory_order_acquire);

      if(p < 3) {
        abort_round.store(true, std::memory_order_release);
        notifier.notify_all();
        waiter.join();
        return 0;
      }

      notifier.notify_all();
      fail("commit_wait did not return after a pre-wait notification");
    }

    waiter.join();

    if(!predicate.load(std::memory_order_acquire)) {
      fail("test predicate unexpectedly reverted");
    }
  }

  return 0;
}

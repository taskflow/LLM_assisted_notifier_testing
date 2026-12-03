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

bool wait_phase(std::atomic<int>& phase, int value, clock_type::time_point deadline) {
  while(clock_type::now() < deadline) {
    if(phase.load(std::memory_order_acquire) == value) {
      return true;
    }
    std::this_thread::yield();
  }
  return phase.load(std::memory_order_acquire) == value;
}

bool wait_flag(std::atomic<bool>& flag, clock_type::time_point deadline) {
  while(clock_type::now() < deadline) {
    if(flag.load(std::memory_order_acquire)) {
      return true;
    }
    std::this_thread::yield();
  }
  return flag.load(std::memory_order_acquire);
}

}  // namespace

int main() {
  constexpr int ROUNDS = 128;
  constexpr auto STAGE_TIMEOUT = std::chrono::seconds(2);
  const auto global_deadline = clock_type::now() + std::chrono::seconds(16);

  for(int round = 0; round < ROUNDS; ++round) {
    if(clock_type::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(2);
    const size_t waiter_index = static_cast<size_t>(round & 1);

    std::atomic<bool> predicate{false};
    std::atomic<int> phase{0};          // 0=start, 1=prepared/pre-commit, 2=commit allowed, 3=done
    std::atomic<bool> notified{false};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_relaxed)) {
        fail("predicate unexpectedly true at waiter start");
      }

      notifier.prepare_wait(waiter_index);

      // This is the second predicate check in the two-phase protocol.  The
      // notifier thread is not allowed to run until after this point, so the
      // waiter must proceed to commit_wait rather than cancel_wait.
      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(waiter_index);
        fail("predicate changed before the targeted prepare/commit window");
      }

      phase.store(1, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
      }

      // The notify call has already completed.  A correct implementation must
      // notice the epoch change and must not block here.
      notifier.commit_wait(waiter_index);

      if(!predicate.load(std::memory_order_acquire)) {
        fail("commit_wait returned without observing the published predicate");
      }

      phase.store(3, std::memory_order_release);
    });

    if(!wait_phase(phase, 1, clock_type::now() + STAGE_TIMEOUT)) {
      fail("waiter did not reach the prepared-before-commit window");
    }

    if(notifier.num_waiters() != 1) {
      fail("prepare_wait did not register exactly one waiter");
    }

    std::thread notifier_thread([&] {
      predicate.store(true, std::memory_order_release);

      switch(round % 3) {
        case 0:
          notifier.notify_all();
          break;
        case 1:
          notifier.notify_one();
          break;
        default:
          notifier.notify_n(1);
          break;
      }

      notified.store(true, std::memory_order_release);
    });

    if(!wait_flag(notified, clock_type::now() + STAGE_TIMEOUT)) {
      fail("notify call did not return while waiter was between prepare_wait and commit_wait");
    }

    notifier_thread.join();

    if(notifier.num_waiters() != 1) {
      fail("notify changed waiter count before commit_wait");
    }

    phase.store(2, std::memory_order_release);

    if(!wait_phase(phase, 3, clock_type::now() + STAGE_TIMEOUT)) {
      fail("commit_wait blocked after a notify between prepare_wait and commit_wait");
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("commit_wait did not unregister the waiter");
    }
  }

  return 0;
}

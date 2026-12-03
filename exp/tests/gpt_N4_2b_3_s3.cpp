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

  constexpr int ROUNDS = 200;
  constexpr auto PHASE_TIMEOUT = 1000ms;
  constexpr auto COMMIT_TIMEOUT = 250ms;
  const auto global_deadline = steady_clock::now() + 24s;

  auto wait_phase = [](std::atomic<int>& phase, int wanted, milliseconds timeout) {
    const auto deadline = steady_clock::now() + timeout;
    while(steady_clock::now() < deadline) {
      if(phase.load(std::memory_order_acquire) == wanted) {
        return true;
      }
      std::this_thread::yield();
    }
    return phase.load(std::memory_order_acquire) == wanted;
  };

  for(int round = 0; round < ROUNDS; ++round) {
    if(steady_clock::now() > global_deadline) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    auto* notifier = new tf::NonblockingNotifier(1);

    std::atomic<bool> predicate {false};
    std::atomic<int> phase {0};
    std::atomic<bool> done {false};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_acquire)) {
        done.store(true, std::memory_order_release);
        return;
      }

      notifier->prepare_wait(0);
      phase.store(1, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) < 2) {
        std::this_thread::yield();
      }

      if(predicate.load(std::memory_order_acquire)) {
        notifier->cancel_wait(0);
        done.store(true, std::memory_order_release);
        return;
      }

      // The waiter has completed the mandatory predicate recheck and is now
      // exactly in the window between prepare_wait and commit_wait.
      phase.store(3, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) < 4) {
        std::this_thread::yield();
      }

      notifier->commit_wait(0);
      done.store(true, std::memory_order_release);
    });

    if(!wait_phase(phase, 1, PHASE_TIMEOUT)) {
      fail("waiter did not reach prepare_wait");
    }

    phase.store(2, std::memory_order_release);

    if(!wait_phase(phase, 3, PHASE_TIMEOUT)) {
      fail("waiter did not reach the prepare-to-commit window");
    }

    // Interleave the notification while the waiter is prepared but not yet
    // committed. The waiter already rechecked the predicate as false, so a
    // correct notifier must make the subsequent commit_wait return rather
    // than lose this wakeup.
    predicate.store(true, std::memory_order_release);
    notifier->notify_one();

    phase.store(4, std::memory_order_release);

    const auto deadline = steady_clock::now() + COMMIT_TIMEOUT;
    while(steady_clock::now() < deadline) {
      if(done.load(std::memory_order_acquire)) {
        break;
      }
      std::this_thread::yield();
    }

    if(!done.load(std::memory_order_acquire)) {
      fail("notify_one during prepare_wait-to-commit_wait window was lost");
    }

    waiter.join();
    delete notifier;
  }

  return 0;
}

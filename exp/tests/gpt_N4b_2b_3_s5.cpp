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
  constexpr auto START_TIMEOUT = milliseconds(2000);
  constexpr auto RETURN_TIMEOUT = milliseconds(2000);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};
    std::atomic<int> phase {0};
    std::atomic<bool> returned {false};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_acquire)) {
        fail("predicate true before waiter started");
      }

      notifier.prepare_wait(0);

      // This is the required predicate re-check after prepare_wait.
      // It must be false here; the notifying thread is held back until after
      // this point, placing the notify exactly in the prepare/commit window.
      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        fail("predicate changed before controlled interleaving point");
      }

      phase.store(1, std::memory_order_release);
      phase.notify_one();

      while(phase.load(std::memory_order_acquire) != 2) {
        phase.wait(1, std::memory_order_acquire);
      }

      // The notifier call has already happened while this thread was a
      // pre-waiter. A correct implementation must treat that notification as
      // waking this pre-waiter, so commit_wait must not park indefinitely.
      notifier.commit_wait(0);

      returned.store(true, std::memory_order_release);
      returned.notify_one();
    });

    const auto start_deadline = steady_clock::now() + START_TIMEOUT;
    while(phase.load(std::memory_order_acquire) != 1) {
      if(steady_clock::now() > start_deadline) {
        fail("waiter did not reach post-prepare pre-commit window");
      }
      std::this_thread::yield();
    }

    // Interleave the notifier call precisely after prepare_wait and after the
    // waiter has re-checked the predicate as false, but before commit_wait.
    predicate.store(true, std::memory_order_release);
    notifier.notify_one();

    phase.store(2, std::memory_order_release);
    phase.notify_one();

    const auto return_deadline = steady_clock::now() + RETURN_TIMEOUT;
    while(!returned.load(std::memory_order_acquire)) {
      if(steady_clock::now() > return_deadline) {
        fail("notify_one during prepare/commit window was lost; commit_wait did not return");
      }
      std::this_thread::yield();
    }

    waiter.join();

    if(!predicate.load(std::memory_order_acquire)) {
      fail("predicate lost after notification");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter remained committed after pre-wait notification");
    }
  }

  return 0;
}

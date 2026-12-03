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
  constexpr int MAX_ROUNDS = 2000;
  const auto overall_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);

  for(int round = 1; round <= MAX_ROUNDS && std::chrono::steady_clock::now() < overall_deadline; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};
    std::atomic<bool> checked_after_prepare {false};
    std::atomic<bool> enter_commit {false};
    std::atomic<bool> done {false};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_seq_cst)) {
        fail("predicate unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);

      // This is the protocol's second predicate check.  The notifier call below
      // is deliberately placed after this check but before commit_wait.
      if(predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        fail("predicate became true before the controlled notify point");
      }

      checked_after_prepare.store(true, std::memory_order_release);
      checked_after_prepare.notify_one();

      for(;;) {
        if(enter_commit.load(std::memory_order_acquire)) {
          break;
        }
        enter_commit.wait(false, std::memory_order_relaxed);
      }

      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_acquire)) {
        fail("commit_wait returned while predicate was still false");
      }

      done.store(true, std::memory_order_release);
      done.notify_one();
    });

    for(;;) {
      if(checked_after_prepare.load(std::memory_order_acquire)) {
        break;
      }
      checked_after_prepare.wait(false, std::memory_order_relaxed);
    }

    // Interleave the notify exactly in the prepare_wait -> commit_wait window:
    // the waiter has prepared and re-checked the false predicate, but it is
    // still barred from entering commit_wait.
    predicate.store(true, std::memory_order_release);
    notifier.notify_one();

    enter_commit.store(true, std::memory_order_release);
    enter_commit.notify_one();

    const auto round_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);

    while(!done.load(std::memory_order_acquire) &&
          std::chrono::steady_clock::now() < round_deadline) {
      if(notifier.num_waiters() != 0) {
        fail("waiter committed/parked after notify_one during prepare_wait-to-commit_wait window");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    if(!done.load(std::memory_order_acquire)) {
      fail("commit_wait did not return after notify_one during prepare_wait-to-commit_wait window");
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("notifier retained a committed waiter after the round completed");
    }
  }

  return 0;
}

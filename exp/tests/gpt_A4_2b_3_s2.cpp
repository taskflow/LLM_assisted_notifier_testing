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
  using Clock = std::chrono::steady_clock;

  constexpr int ROUNDS = 200;
  constexpr auto PER_WAIT_LIMIT = std::chrono::seconds(2);
  const auto global_deadline = Clock::now() + std::chrono::seconds(22);

  // Intentionally leaked: some AtomicNotifier versions assert in the destructor
  // if commit_wait does not unregister the waiter. The test is about wakeup
  // correctness, not destruction-time accounting.
  auto* notifier = new tf::AtomicNotifier(1);

  for(int round = 1; round <= ROUNDS; ++round) {
    if(Clock::now() + PER_WAIT_LIMIT >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    std::atomic<bool> predicate{false};
    std::atomic<bool> checked_predicate{false};
    std::atomic<bool> allow_commit{false};
    std::atomic<bool> done{false};

    std::thread waiter([&] {
      notifier->prepare_wait(0);

      // This is the second predicate check in the normal two-phase protocol.
      // The notifying thread is deliberately held until after this check, then
      // allowed to notify before commit_wait is entered.
      if(predicate.load(std::memory_order_relaxed)) {
        notifier->cancel_wait(0);
        fail("predicate became true before the controlled notifier call");
      }

      checked_predicate.store(true, std::memory_order_release);

      while(!allow_commit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      // The notify_one call has already happened in the prepare/commit window.
      // A correct AtomicNotifier must observe the epoch change and return
      // immediately rather than blocking forever waiting for a future notify.
      notifier->commit_wait(0);

      if(!predicate.load(std::memory_order_acquire)) {
        fail("commit_wait returned before the notifying thread set the predicate");
      }

      done.store(true, std::memory_order_release);
    });

    auto wait_for_flag = [&](std::atomic<bool>& flag, const char* why) {
      const auto deadline = Clock::now() + PER_WAIT_LIMIT;
      while(!flag.load(std::memory_order_acquire)) {
        const auto now = Clock::now();
        if(now >= deadline || now >= global_deadline) {
          fail(why);
        }
        std::this_thread::yield();
      }
    };

    wait_for_flag(
      checked_predicate,
      "waiter did not reach the prepare_wait-to-commit_wait window"
    );

    // Interleave the notifier call precisely after prepare_wait and the
    // predicate recheck, but before commit_wait.
    predicate.store(true, std::memory_order_relaxed);
    notifier->notify_one();
    allow_commit.store(true, std::memory_order_release);

    wait_for_flag(
      done,
      "commit_wait blocked after notify_one in the prepare_wait-to-commit_wait window"
    );

    waiter.join();
  }

  return 0;
}

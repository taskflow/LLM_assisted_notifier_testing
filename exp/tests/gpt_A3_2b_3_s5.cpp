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

enum Stage {
  START = 0,
  PREPARED = 1,
  ALLOW_CHECK = 2,
  CHECKED_FALSE = 3,
  GO_COMMIT = 4,
  DONE = 5
};

bool wait_for_stage_at_least(
  std::atomic<int>& stage,
  int wanted,
  std::chrono::milliseconds timeout
) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while(std::chrono::steady_clock::now() < deadline) {
    if(stage.load(std::memory_order_acquire) >= wanted) {
      return true;
    }
    std::this_thread::yield();
  }
  return stage.load(std::memory_order_acquire) >= wanted;
}

}  // namespace

int main() {
  constexpr int ROUNDS = 1;
  constexpr auto TIMEOUT = std::chrono::milliseconds(5000);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(1);
    std::atomic<bool> predicate {false};
    std::atomic<int> stage {START};

    std::thread waiter([&] {
      notifier.prepare_wait(0);
      stage.store(PREPARED, std::memory_order_release);

      while(stage.load(std::memory_order_acquire) < ALLOW_CHECK) {
        std::this_thread::yield();
      }

      // This is the normal second predicate check after prepare_wait.
      // The main thread must not notify until after this check has observed false.
      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        fail("waiter saw predicate true before the interleaved notifier call");
      }

      stage.store(CHECKED_FALSE, std::memory_order_release);

      // The notifier call is deliberately interleaved here: after the second
      // predicate check has failed, but before commit_wait starts.
      while(stage.load(std::memory_order_acquire) < GO_COMMIT) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_acquire)) {
        fail("commit_wait returned without observing the notifier's predicate update");
      }

      stage.store(DONE, std::memory_order_release);
    });

    if(!wait_for_stage_at_least(stage, PREPARED, TIMEOUT)) {
      fail("waiter did not complete prepare_wait");
    }

    if(notifier.num_waiters() != 1) {
      fail("prepare_wait did not publish exactly one waiter");
    }

    stage.store(ALLOW_CHECK, std::memory_order_release);

    if(!wait_for_stage_at_least(stage, CHECKED_FALSE, TIMEOUT)) {
      fail("waiter did not reach the post-prepare predicate check");
    }

    // The critical interleaving: publish the predicate and notify after
    // prepare_wait and the second predicate check, but before commit_wait.
    predicate.store(true, std::memory_order_release);
    notifier.notify_all();

    stage.store(GO_COMMIT, std::memory_order_release);

    if(!wait_for_stage_at_least(stage, DONE, TIMEOUT)) {
      fail("commit_wait blocked after notify_all ran between prepare_wait and commit_wait");
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("commit_wait returned without removing the waiter");
    }
  }

  return 0;
}

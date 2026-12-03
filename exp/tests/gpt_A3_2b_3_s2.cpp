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

bool wait_until_true(std::atomic<bool>& flag, Clock::time_point deadline) {
  while(!flag.load(std::memory_order_acquire)) {
    if(Clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

void wait_until_true_or_fail(
  std::atomic<bool>& flag,
  Clock::time_point deadline,
  const char* why
) {
  if(!wait_until_true(flag, deadline)) {
    fail(why);
  }
}

}  // namespace

int main() {
  using namespace std::chrono_literals;

  constexpr int ROUNDS = 1;

  for(int round = 1; round <= ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(1);

    std::atomic<bool> predicate{false};
    std::atomic<bool> waiter_in_transition{false};
    std::atomic<bool> notification_done{false};
    std::atomic<bool> commit_started{false};
    std::atomic<bool> commit_returned{false};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_acquire)) {
        fail("predicate was true before prepare_wait");
      }

      notifier.prepare_wait(0);

      // This is the normal second predicate check performed after prepare_wait.
      // The main thread is not allowed to notify until this check has observed
      // false, placing the notify precisely in the transition window between
      // prepare_wait and commit_wait.
      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        fail("predicate became true before the intended transition window");
      }

      waiter_in_transition.store(true, std::memory_order_release);

      while(!notification_done.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      commit_started.store(true, std::memory_order_release);

      // A correct AtomicNotifier must not block here: the notifier call was
      // completed after prepare_wait and before commit_wait, so the epoch should
      // already differ from the waiter's saved epoch.
      notifier.commit_wait(0);

      commit_returned.store(true, std::memory_order_release);
    });

    wait_until_true_or_fail(
      waiter_in_transition,
      Clock::now() + 5s,
      "waiter did not reach the prepare_wait/commit_wait transition"
    );

    predicate.store(true, std::memory_order_release);

    // This is the targeted interleaving: notify while the waiter is prepared,
    // has already rechecked the predicate as false, but has not yet committed.
    notifier.notify_all();

    notification_done.store(true, std::memory_order_release);

    wait_until_true_or_fail(
      commit_started,
      Clock::now() + 5s,
      "waiter did not enter commit_wait after transition-window notify"
    );

    if(!wait_until_true(commit_returned, Clock::now() + 5s)) {
      // Try to release a stuck waiter before reporting.  fail() exits the
      // process, so this is only best-effort cleanup and diagnostic clarity.
      notifier.notify_one();
      fail("commit_wait blocked after notify interleaved between prepare_wait and commit_wait");
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("waiter count was not decremented after commit_wait returned");
    }
  }

  return 0;
}

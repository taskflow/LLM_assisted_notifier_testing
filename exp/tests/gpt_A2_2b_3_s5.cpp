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

inline void check_deadline(const Clock::time_point& deadline, const char* why) {
  if(Clock::now() > deadline) {
    fail(why);
  }
}

}  // namespace

int main() {
  constexpr int ROUNDS = 256;

  const auto deadline = Clock::now() + std::chrono::seconds(23);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    check_deadline(deadline, "global timeout before starting round");

    tf::AtomicNotifier notifier(1);

    std::atomic<int> prepared {0};
    std::atomic<int> notify_done {0};
    std::atomic<int> go_commit {0};
    std::atomic<int> commit_done {0};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      prepared.store(1, std::memory_order_release);

      // Stay precisely in the prepare_wait -> commit_wait window until the
      // notifier call has definitely happened.
      while(!go_commit.load(std::memory_order_acquire)) {
        check_deadline(deadline, "timeout waiting to enter commit_wait");
        std::this_thread::yield();
      }

      notifier.commit_wait(0);
      commit_done.store(1, std::memory_order_release);
    });

    std::thread notifying_thread([&] {
      while(!prepared.load(std::memory_order_acquire)) {
        check_deadline(deadline, "timeout waiting for prepare_wait");
        std::this_thread::yield();
      }

      // This call is intentionally interleaved after prepare_wait has published
      // the waiter but before commit_wait is allowed to run.
      notifier.notify_one();

      notify_done.store(1, std::memory_order_release);
    });

    while(!prepared.load(std::memory_order_acquire)) {
      check_deadline(deadline, "timeout waiting for waiter to prepare");
      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 1) {
      fail("prepare_wait did not publish exactly one waiter");
    }

    while(!notify_done.load(std::memory_order_acquire)) {
      check_deadline(deadline, "notify_one did not return while waiter was between prepare_wait and commit_wait");
      std::this_thread::yield();
    }

    notifying_thread.join();

    // The notification should only advance the epoch; the waiter count should
    // remain present until commit_wait consumes the already-advanced epoch.
    if(notifier.num_waiters() != 1) {
      fail("notify_one changed waiter count before commit_wait");
    }

    go_commit.store(1, std::memory_order_release);

    while(!commit_done.load(std::memory_order_acquire)) {
      check_deadline(deadline, "commit_wait blocked after notify_one occurred between prepare_wait and commit_wait");
      std::this_thread::yield();
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("commit_wait returned without removing the waiter");
    }
  }

  return 0;
}

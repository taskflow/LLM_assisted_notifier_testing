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

template <typename P>
void wait_or_fail(P&& pred,
                  std::chrono::steady_clock::time_point deadline,
                  const char* why) {
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

int main() {
  using clock = std::chrono::steady_clock;

  constexpr int ROUNDS = 200;
  constexpr auto ROUND_TIMEOUT = std::chrono::seconds(5);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(1);

    std::atomic<bool> predicate {false};
    std::atomic<bool> prepared {false};
    std::atomic<bool> notify_done {false};
    std::atomic<bool> may_commit {false};
    std::atomic<bool> waiter_done {false};

    const auto deadline = clock::now() + ROUND_TIMEOUT;

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_acquire)) {
        fail("predicate unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);
      prepared.store(true, std::memory_order_release);

      while(!may_commit.load(std::memory_order_acquire)) {
        if(clock::now() >= deadline) {
          fail("notifier did not run while waiter was between prepare_wait and commit_wait");
        }
        std::this_thread::yield();
      }

      if(!predicate.load(std::memory_order_acquire)) {
        fail("predicate not visible after notifier completed");
      }

      notifier.commit_wait(0);
      waiter_done.store(true, std::memory_order_release);
    });

    wait_or_fail(
      [&] { return prepared.load(std::memory_order_acquire); },
      deadline,
      "waiter did not reach the post-prepare_wait window"
    );

    if(notifier.num_waiters() != 1) {
      fail("prepare_wait did not publish exactly one waiter");
    }

    std::thread notifying_thread([&] {
      predicate.store(true, std::memory_order_release);

      // This call is deliberately made after prepare_wait has completed and
      // before the waiter is allowed to enter commit_wait.
      notifier.notify_all();

      notify_done.store(true, std::memory_order_release);
      may_commit.store(true, std::memory_order_release);
    });

    wait_or_fail(
      [&] { return notify_done.load(std::memory_order_acquire); },
      deadline,
      "notify_all did not return during the prepare_wait/commit_wait window"
    );

    wait_or_fail(
      [&] { return waiter_done.load(std::memory_order_acquire); },
      deadline,
      "commit_wait blocked after notify_all ran between prepare_wait and commit_wait"
    );

    notifying_thread.join();
    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("waiter count was not cleared after commit_wait returned");
    }
  }

  return 0;
}

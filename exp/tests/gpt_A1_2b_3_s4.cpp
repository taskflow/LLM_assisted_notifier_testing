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

static bool wait_true(
  const std::atomic<bool>& flag,
  std::chrono::steady_clock::time_point deadline
) {
  while(!flag.load(std::memory_order_acquire)) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

int main() {
  using clock = std::chrono::steady_clock;
  using namespace std::chrono;

  constexpr int MAX_ROUNDS = 6;
  const auto global_deadline = clock::now() + seconds(23);

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(clock::now() + seconds(6) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(1);

    std::atomic<bool> predicate{false};
    std::atomic<bool> checked_false{false};
    std::atomic<bool> notify_done{false};
    std::atomic<bool> ready_to_commit{false};
    std::atomic<bool> allow_commit{false};
    std::atomic<bool> entered_commit{false};
    std::atomic<bool> commit_done{false};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      // This is the second predicate check in the two-phase protocol.
      // The notifying thread is deliberately not allowed to run until this
      // check has observed false, so the notify is forced into the window
      // between prepare_wait and commit_wait.
      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        fail("predicate unexpectedly true immediately after prepare_wait");
      }

      checked_false.store(true, std::memory_order_release);

      const auto notify_deadline = clock::now() + seconds(3);
      while(!notify_done.load(std::memory_order_acquire)) {
        if(clock::now() >= notify_deadline) {
          notifier.cancel_wait(0);
          fail("notifier call did not complete while waiter was between prepare and commit");
        }
        std::this_thread::yield();
      }

      ready_to_commit.store(true, std::memory_order_release);

      const auto allow_deadline = clock::now() + seconds(3);
      while(!allow_commit.load(std::memory_order_acquire)) {
        if(clock::now() >= allow_deadline) {
          notifier.cancel_wait(0);
          fail("test harness did not release waiter to commit_wait");
        }
        std::this_thread::yield();
      }

      entered_commit.store(true, std::memory_order_release);
      notifier.commit_wait(0);
      commit_done.store(true, std::memory_order_release);
    });

    if(!wait_true(checked_false, clock::now() + seconds(1))) {
      fail("waiter did not reach the post-prepare predicate check");
    }

    std::thread notifying_thread([&] {
      predicate.store(true, std::memory_order_release);
      notifier.notify_one();
      notify_done.store(true, std::memory_order_release);
    });

    notifying_thread.join();

    if(!notify_done.load(std::memory_order_acquire)) {
      fail("notifier thread joined without publishing completion");
    }

    if(!wait_true(ready_to_commit, clock::now() + seconds(1))) {
      fail("waiter did not reach the prepare_wait-to-commit_wait transition");
    }

    if(notifier.num_waiters() != 1) {
      fail("waiter count was not one before commit_wait");
    }

    allow_commit.store(true, std::memory_order_release);

    if(!wait_true(entered_commit, clock::now() + seconds(1))) {
      fail("waiter did not enter commit_wait");
    }

    bool used_rescue_notify = false;

    if(!wait_true(commit_done, clock::now() + seconds(2))) {
      used_rescue_notify = true;

      const auto rescue_deadline = clock::now() + seconds(1);
      while(!commit_done.load(std::memory_order_acquire) && clock::now() < rescue_deadline) {
        notifier.notify_all();
        std::this_thread::sleep_for(milliseconds(1));
      }

      if(!commit_done.load(std::memory_order_acquire)) {
        fail("commit_wait did not return even after rescue notifications");
      }
    }

    waiter.join();

    if(used_rescue_notify) {
      fail("commit_wait blocked after notify_one occurred between prepare_wait and commit_wait");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter count was not zero after commit_wait returned");
    }
  }

  return 0;
}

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

bool wait_until_eq(
  const std::atomic<int>& value,
  int target,
  std::chrono::steady_clock::time_point deadline
) {
  unsigned spins = 0;
  while(value.load(std::memory_order_acquire) != target) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    if(++spins < 256) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  return true;
}

}  // namespace

int main() {
  using clock = std::chrono::steady_clock;

  tf::NonblockingNotifier notifier(1);

  std::atomic<int> start_round{-1};
  std::atomic<int> prepared_round{-1};
  std::atomic<int> notified_round{-1};
  std::atomic<int> done_round{-1};
  std::atomic<bool> stop{false};

  std::thread waiter([&] {
    for(int r = 0;; ++r) {
      unsigned spins = 0;
      while(!stop.load(std::memory_order_acquire) &&
            start_round.load(std::memory_order_acquire) < r) {
        if(++spins < 256) {
          std::this_thread::yield();
        }
        else {
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
      }

      if(stop.load(std::memory_order_acquire)) {
        return;
      }

      notifier.prepare_wait(0);

      // This marks the exact window under test: prepare_wait has completed,
      // but commit_wait has not yet been allowed to run.
      prepared_round.store(r, std::memory_order_release);

      spins = 0;
      while(!stop.load(std::memory_order_acquire) &&
            notified_round.load(std::memory_order_acquire) < r) {
        if(++spins < 256) {
          std::this_thread::yield();
        }
        else {
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
      }

      if(stop.load(std::memory_order_acquire)) {
        return;
      }

      // If notify_one correctly observed the pre-waiter, this must return
      // immediately rather than parking.
      notifier.commit_wait(0);

      done_round.store(r, std::memory_order_release);
    }
  });

  constexpr int MAX_ROUNDS = 4096;
  const auto global_deadline = clock::now() + std::chrono::seconds(20);

  int completed = 0;

  for(int r = 0; r < MAX_ROUNDS; ++r) {
    if(clock::now() + std::chrono::seconds(6) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    start_round.store(r, std::memory_order_release);

    if(!wait_until_eq(
         prepared_round,
         r,
         clock::now() + std::chrono::seconds(3))) {
      fail("waiter did not reach the prepare_wait/commit_wait window");
    }

    if(notifier.num_waiters() != 0) {
      fail("prepare_wait created a committed waiter before commit_wait");
    }

    // The notifier call is deliberately interleaved after prepare_wait and
    // before commit_wait. A correct implementation accounts for the pre-waiter
    // by advancing the epoch, so the following commit_wait returns without
    // parking.
    notifier.notify_one();

    notified_round.store(r, std::memory_order_release);

    if(!wait_until_eq(
         done_round,
         r,
         clock::now() + std::chrono::seconds(3))) {
      fail("commit_wait parked after notify_one during the pre-wait window");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter remained committed after pre-wait notification");
    }

    ++completed;
  }

  if(completed == 0) {
    fail("test completed no rounds");
  }

  stop.store(true, std::memory_order_release);
  start_round.store(1000000000, std::memory_order_release);
  notified_round.store(1000000000, std::memory_order_release);

  waiter.join();

  return 0;
}

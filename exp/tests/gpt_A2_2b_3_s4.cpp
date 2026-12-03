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
  std::setvbuf(stderr, nullptr, _IONBF, 0);

  constexpr int ROUNDS = 2000;

  tf::AtomicNotifier notifier(1);

  std::atomic<bool> predicate{false};

  std::atomic<int> start_round{0};
  std::atomic<int> ready_in_window{0};
  std::atomic<int> notify_done{0};
  std::atomic<int> entering_commit{0};
  std::atomic<int> done_round{0};

  std::thread waiter([&] {
    for(int r = 1; r <= ROUNDS; ++r) {
      while(start_round.load(std::memory_order_acquire) < r) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(0);

      // This is the predicate check that, in the intended protocol, occurs
      // between prepare_wait and commit_wait.  The notifier is not allowed to
      // run until after this check has observed false.
      if(predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        fail("predicate was true before the interleaved notify");
      }

      ready_in_window.store(r, std::memory_order_release);

      // Hold the waiter in the prepare_wait -> commit_wait window until the
      // notifying thread has both set the predicate and completed notify_one.
      while(notify_done.load(std::memory_order_acquire) < r) {
        std::this_thread::yield();
      }

      if(!predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        fail("predicate was not visible after the interleaved notify");
      }

      entering_commit.store(r, std::memory_order_release);

      // Correct behavior: since notify_one ran after prepare_wait and before
      // commit_wait, the epoch must have advanced and commit_wait must not
      // block waiting for a future notification.
      notifier.commit_wait(0);

      done_round.store(r, std::memory_order_release);
    }
  });

  std::thread notifying_thread([&] {
    for(int r = 1; r <= ROUNDS; ++r) {
      while(ready_in_window.load(std::memory_order_acquire) < r) {
        std::this_thread::yield();
      }

      predicate.store(true, std::memory_order_seq_cst);
      notifier.notify_one();

      notify_done.store(r, std::memory_order_release);
    }
  });

  for(int r = 1; r <= ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);

    if(notifier.num_waiters() != 0) {
      fail("previous round left a waiter registered");
    }

    predicate.store(false, std::memory_order_seq_cst);
    start_round.store(r, std::memory_order_release);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);

    while(done_round.load(std::memory_order_acquire) < r) {
      if(std::chrono::steady_clock::now() > deadline) {
        if(ready_in_window.load(std::memory_order_acquire) < r) {
          fail("waiter did not reach the prepare_wait-to-commit_wait window");
        }
        if(notify_done.load(std::memory_order_acquire) < r) {
          fail("notifier did not complete while waiter was in the transition window");
        }
        if(entering_commit.load(std::memory_order_acquire) < r) {
          fail("waiter did not enter commit_wait after the interleaved notify");
        }
        fail("commit_wait blocked after notify_one ran between prepare_wait and commit_wait");
      }
      std::this_thread::yield();
    }

    if(!predicate.load(std::memory_order_seq_cst)) {
      fail("predicate was false after completed round");
    }

    if(notifier.num_waiters() != 0) {
      fail("commit_wait returned without unregistering the waiter");
    }
  }

  waiter.join();
  notifying_thread.join();

  if(notifier.num_waiters() != 0) {
    fail("notifier still has registered waiters at test end");
  }

  return 0;
}

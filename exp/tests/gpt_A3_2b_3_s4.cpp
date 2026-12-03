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
  using clock = std::chrono::steady_clock;

  constexpr int ROUNDS = 100;
  const auto deadline = clock::now() + std::chrono::seconds(22);

  tf::AtomicNotifier notifier(1);

  std::atomic<bool> predicate{false};

  std::atomic<int> start_round{0};
  std::atomic<int> in_prepare_commit_window{0};
  std::atomic<int> allow_commit{0};
  std::atomic<int> done_round{0};

  auto wait_until = [&](auto&& pred) {
    unsigned spins = 0;
    while(!pred()) {
      if(clock::now() >= deadline) {
        return false;
      }
      if((++spins & 0x3ffu) == 0) {
        std::this_thread::yield();
      }
    }
    return true;
  };

  std::thread waiter([&] {
    for(int r = 1; r <= ROUNDS; ++r) {
      while(start_round.load(std::memory_order_acquire) < r) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(0);

      // This is the predicate check between prepare_wait and commit_wait.
      // The main thread will not set predicate or notify until this check
      // has definitely observed false.
      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        fail("predicate was true before the interleaved notify");
      }

      // Park the waiter in the vulnerable window.  At this point the waiter
      // count is published by prepare_wait, but commit_wait has not started.
      in_prepare_commit_window.store(r, std::memory_order_release);

      while(allow_commit.load(std::memory_order_acquire) < r) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_acquire)) {
        fail("commit_wait returned while predicate was still false");
      }

      done_round.store(r, std::memory_order_release);
    }
  });

  for(int r = 1; r <= ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    if(clock::now() >= deadline) {
      fail("test exceeded its time budget");
    }

    predicate.store(false, std::memory_order_release);
    start_round.store(r, std::memory_order_release);

    if(!wait_until([&] {
      return in_prepare_commit_window.load(std::memory_order_acquire) == r;
    })) {
      fail("waiter did not reach the prepare_wait/commit_wait window");
    }

    if(notifier.num_waiters() != 1) {
      fail("prepare_wait did not publish exactly one waiter");
    }

    // Interleave the notification exactly in the window after prepare_wait
    // and the predicate re-check, but before commit_wait.
    predicate.store(true, std::memory_order_release);
    notifier.notify_all();

    allow_commit.store(r, std::memory_order_release);

    if(!wait_until([&] {
      return done_round.load(std::memory_order_acquire) == r;
    })) {
      fail("commit_wait blocked after notify_all ran between prepare_wait and commit_wait");
    }

    if(notifier.num_waiters() != 0) {
      fail("commit_wait returned without removing the waiter");
    }
  }

  waiter.join();
  return 0;
}

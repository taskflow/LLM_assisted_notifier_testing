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

template <typename Pred>
bool wait_until(Pred&& pred, std::chrono::steady_clock::time_point deadline) {
  int spins = 0;
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    if(spins++ < 1000) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  return true;
}

int main() {
  using namespace std::chrono_literals;

  constexpr int ROUNDS = 100;

  for(int round = 1; round <= ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    auto* notifier = new tf::AtomicNotifier(1);

    std::atomic<int> phase {0};
    std::atomic<bool> go {false};
    std::atomic<bool> done {false};
    std::atomic<bool> predicate {false};

    std::thread waiter([&] {
      notifier->prepare_wait(0);

      // The waiter is now deliberately parked in the protocol window between
      // prepare_wait and commit_wait.  The main thread will notify while we are
      // in this window.
      phase.store(1, std::memory_order_release);

      while(!go.load(std::memory_order_acquire)) {
        go.wait(false, std::memory_order_acquire);
      }

      if(!predicate.load(std::memory_order_acquire)) {
        fail("waiter did not observe predicate after controlled handoff");
      }

      // This commit_wait must not block: the notify_one call happened after
      // prepare_wait registered this waiter and before this commit_wait began.
      notifier->commit_wait(0);

      done.store(true, std::memory_order_release);
      done.notify_one();
    });

    if(!wait_until([&] {
          return phase.load(std::memory_order_acquire) == 1;
        }, std::chrono::steady_clock::now() + 5s)) {
      fail("waiter did not reach the prepare_wait/commit_wait window");
    }

    if(notifier->num_waiters() != 1) {
      fail("prepare_wait did not register exactly one waiter");
    }

    // Interleave the notification while the waiter is between prepare_wait and
    // commit_wait.  A correct AtomicNotifier advances the epoch here, so the
    // later commit_wait observes that it has already been notified.
    predicate.store(true, std::memory_order_release);
    notifier->notify_one();

    go.store(true, std::memory_order_release);
    go.notify_one();

    if(!wait_until([&] {
          return done.load(std::memory_order_acquire);
        }, std::chrono::steady_clock::now() + 5s)) {
      fail("commit_wait blocked after notify_one occurred between prepare_wait and commit_wait");
    }

    waiter.join();

    if(notifier->num_waiters() != 0) {
      fail("commit_wait returned but did not clear the waiter count");
    }

    delete notifier;
  }

  return 0;
}

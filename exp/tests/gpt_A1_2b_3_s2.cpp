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
  using namespace std::chrono;

  constexpr int ROUNDS = 128;
  constexpr auto PREPARE_TIMEOUT = seconds(5);
  constexpr auto COMMIT_TIMEOUT  = seconds(5);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);

    auto* notifier = new tf::AtomicNotifier(1);

    std::atomic<int> phase{0};
    std::atomic<bool> done{false};

    std::thread waiter([&] {
      notifier->prepare_wait(0);

      // Signal that prepare_wait has fully returned.  The main thread will call
      // notify_one while this thread is held here, before commit_wait starts.
      phase.store(1, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
      }

      notifier->commit_wait(0);
      done.store(true, std::memory_order_release);
    });

    const auto prepare_deadline = steady_clock::now() + PREPARE_TIMEOUT;
    while(phase.load(std::memory_order_acquire) != 1) {
      if(steady_clock::now() >= prepare_deadline) {
        fail("waiter did not reach the prepare_wait/commit_wait window");
      }
      std::this_thread::yield();
    }

    if(notifier->num_waiters() != 1) {
      fail("prepare_wait did not publish exactly one waiter");
    }

    // This is the targeted interleaving: the notification happens after
    // prepare_wait has completed and before commit_wait is allowed to begin.
    notifier->notify_one();

    if(notifier->num_waiters() != 1) {
      fail("notify_one changed the waiter count before commit_wait");
    }

    phase.store(2, std::memory_order_release);

    const auto commit_deadline = steady_clock::now() + COMMIT_TIMEOUT;
    while(!done.load(std::memory_order_acquire)) {
      if(steady_clock::now() >= commit_deadline) {
        fail("commit_wait missed a notify_one issued between prepare_wait and commit_wait");
      }
      std::this_thread::yield();
    }

    waiter.join();

    if(notifier->num_waiters() != 0) {
      fail("commit_wait returned without removing the waiter");
    }

    delete notifier;
  }

  return 0;
}

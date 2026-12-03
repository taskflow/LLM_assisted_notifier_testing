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
  constexpr auto TIMEOUT = seconds(5);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(1);

    std::atomic<int> phase{0};
    std::atomic<bool> done{false};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      phase.store(1, std::memory_order_release);

      while(phase.load(std::memory_order_acquire) == 1) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);

      done.store(true, std::memory_order_release);
    });

    const auto prepared_deadline = steady_clock::now() + TIMEOUT;
    while(phase.load(std::memory_order_acquire) != 1) {
      if(steady_clock::now() > prepared_deadline) {
        fail("waiter did not reach prepare_wait");
      }
      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 1) {
      fail("prepare_wait did not publish exactly one waiter");
    }

    // This is the targeted interleaving: notify after prepare_wait has
    // registered the waiter, but before the waiter is allowed to enter
    // commit_wait.  A correct notifier records the epoch transition, so
    // commit_wait must return immediately rather than blocking on a lost wake.
    notifier.notify_all();

    phase.store(2, std::memory_order_release);

    const auto done_deadline = steady_clock::now() + TIMEOUT;
    while(!done.load(std::memory_order_acquire)) {
      if(steady_clock::now() > done_deadline) {
        fail("commit_wait blocked after notify between prepare_wait and commit_wait");
      }
      std::this_thread::yield();
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("commit_wait returned without unregistering the waiter");
    }
  }

  return 0;
}

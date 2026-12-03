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

bool wait_for_true(const std::atomic<bool>& flag, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while(std::chrono::steady_clock::now() < deadline) {
    if(flag.load(std::memory_order_acquire)) {
      return true;
    }
    std::this_thread::yield();
  }
  return flag.load(std::memory_order_acquire);
}

}  // namespace

int main() {
  constexpr int ROUNDS = 3;

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> prepared {false};
    std::atomic<bool> proceed_to_commit {false};
    std::atomic<bool> done {false};

    std::thread waiter([&] {
      notifier.prepare_wait(0);

      prepared.store(true, std::memory_order_release);

      while(!proceed_to_commit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);

      done.store(true, std::memory_order_release);
    });

    if(!wait_for_true(prepared, std::chrono::milliseconds(2000))) {
      fail("waiter did not reach the prepare_wait/commit_wait window");
    }

    // This is the targeted interleaving: notify while the waiter is already in
    // the pre-wait state but before it is allowed to call commit_wait.
    notifier.notify_one();

    proceed_to_commit.store(true, std::memory_order_release);

    if(!wait_for_true(done, std::chrono::milliseconds(5000))) {
      fail("commit_wait did not return after notify_one during the prepare_wait/commit_wait window");
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("notifier reports a committed waiter after a pre-wait notification");
    }
  }

  return 0;
}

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

constexpr int ROUNDS = 3;
constexpr auto ROUND_TIMEOUT = std::chrono::seconds(5);

template <typename Pred>
bool wait_until(Pred&& pred, std::chrono::steady_clock::time_point deadline) {
  unsigned spins = 0;
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }

    if((++spins & 0x3ffu) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

}  // namespace

int main() {
  tf::AtomicNotifier notifier(1);

  std::atomic<int> command{0};
  std::atomic<int> prepared{0};
  std::atomic<int> proceed{0};
  std::atomic<int> finished{0};

  std::thread waiter([&] {
    for(int round = 1; round <= ROUNDS; ++round) {
      while(command.load(std::memory_order_acquire) < round) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(0);

      // Main will observe this and call notify_one before allowing us to enter
      // commit_wait.  This pins the notify call inside the prepare/commit gap.
      prepared.store(round, std::memory_order_release);

      while(proceed.load(std::memory_order_acquire) < round) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);
      finished.store(round, std::memory_order_release);
    }
  });

  for(int round = 1; round <= ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    const auto deadline = std::chrono::steady_clock::now() + ROUND_TIMEOUT;

    command.store(round, std::memory_order_release);

    if(!wait_until(
         [&] { return prepared.load(std::memory_order_acquire) >= round; },
         deadline)) {
      fail("waiter did not reach the prepared pre-commit window");
    }

    if(notifier.num_waiters() != 1) {
      fail("prepare_wait did not publish exactly one waiter before notification");
    }

    // The critical interleaving: the notification is completed after
    // prepare_wait, but before the waiter is allowed to call commit_wait.
    notifier.notify_one();

    proceed.store(round, std::memory_order_release);

    if(!wait_until(
         [&] { return finished.load(std::memory_order_acquire) >= round; },
         deadline)) {
      fail("commit_wait blocked after notify_one completed between prepare_wait and commit_wait");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter count was not cleared after commit_wait returned");
    }
  }

  waiter.join();
  return 0;
}

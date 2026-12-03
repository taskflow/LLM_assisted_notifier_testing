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

bool wait_until_at_least(
  std::atomic<int>& phase,
  int target,
  std::chrono::steady_clock::duration timeout
) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while(phase.load(std::memory_order_seq_cst) < target) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

void run_round(int round) {

  tf::NonblockingNotifier notifier(2);

  std::atomic<bool> predicate {false};
  std::atomic<int> phase {0};
  // phase:
  //   0: waiter not started
  //   1: waiter has completed prepare_wait
  //   2: waiter has rechecked predicate as false and is paused just before commit_wait
  //   3: notifier call has been made; waiter may now enter commit_wait
  //   4: waiter returned from commit_wait

  std::thread waiter([&] {
    if(predicate.load(std::memory_order_seq_cst)) {
      fail("predicate was true before waiter started");
    }

    notifier.prepare_wait(0);
    phase.store(1, std::memory_order_seq_cst);

    // This is the required second predicate check after prepare_wait.
    // The main thread must not notify until this has been observed false.
    if(predicate.load(std::memory_order_seq_cst)) {
      fail("predicate became true before the controlled commit_wait window");
    }

    // We are now exactly in the window between the post-prepare predicate
    // check and commit_wait.
    phase.store(2, std::memory_order_seq_cst);

    while(phase.load(std::memory_order_seq_cst) < 3) {
      std::this_thread::yield();
    }

    notifier.commit_wait(0);

    if(!predicate.load(std::memory_order_seq_cst)) {
      fail("commit_wait returned while predicate was still false");
    }

    phase.store(4, std::memory_order_seq_cst);
  });

  constexpr auto per_step_timeout = std::chrono::seconds(6);

  if(!wait_until_at_least(phase, 2, per_step_timeout)) {
    fail("waiter did not reach the prepare_wait-to-commit_wait window");
  }

  if(predicate.load(std::memory_order_seq_cst)) {
    fail("predicate changed before notifier interleaving");
  }

  // Interleave the notifier call after the waiter has prepared and rechecked
  // the predicate as false, but before it is allowed to call commit_wait.
  predicate.store(true, std::memory_order_seq_cst);

  switch(round % 3) {
    case 0:
      notifier.notify_one();
      break;
    case 1:
      notifier.notify_n(1);
      break;
    default:
      notifier.notify_all();
      break;
  }

  phase.store(3, std::memory_order_seq_cst);

  if(!wait_until_at_least(phase, 4, per_step_timeout)) {
    fail("lost wakeup: notifier call during prepare/commit window did not release waiter");
  }

  waiter.join();

  if(notifier.num_waiters() != 0) {
    fail("waiter remained committed after returning from commit_wait");
  }
}

}  // namespace

int main() {

  constexpr int max_rounds = 300;
  const auto suite_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(12);

  for(int round = 1; round <= max_rounds; ++round) {
    if(std::chrono::steady_clock::now() >= suite_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    run_round(round);
  }

  return 0;
}

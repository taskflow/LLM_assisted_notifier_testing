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

void notify_by_round(tf::NonblockingNotifier& notifier, int round) {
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
}

void run_round(int round) {

  // Use capacity 2 so notify_n(1) exercises the notify_n path rather than
  // degenerating into notify_all().
  tf::NonblockingNotifier notifier(2);

  std::atomic<bool> predicate {false};
  std::atomic<int> phase {0};

  // phase:
  //   0: waiter not started
  //   1: waiter completed prepare_wait
  //   2: waiter rechecked predicate as false and is entering commit_wait
  //   3: commit_wait returned

  std::thread waiter([&] {
    if(predicate.load(std::memory_order_seq_cst)) {
      fail("predicate was true before waiter started");
    }

    notifier.prepare_wait(0);
    phase.store(1, std::memory_order_seq_cst);

    if(predicate.load(std::memory_order_seq_cst)) {
      notifier.cancel_wait(0);
      fail("predicate became true before the post-prepare check");
    }

    phase.store(2, std::memory_order_seq_cst);

    // Correct behavior: with predicate still false and no notification yet,
    // this must not return.
    notifier.commit_wait(0);

    phase.store(3, std::memory_order_seq_cst);

    if(!predicate.load(std::memory_order_seq_cst)) {
      fail("commit_wait returned before predicate became true");
    }
  });

  constexpr auto setup_timeout = std::chrono::seconds(5);

  if(!wait_until_at_least(phase, 2, setup_timeout)) {
    fail("waiter did not reach commit_wait entry point");
  }

  if(predicate.load(std::memory_order_seq_cst)) {
    fail("predicate changed before notifier interleaving");
  }

  // This is the part the original test was missing.  Give the waiter time to
  // actually execute commit_wait while the predicate is still false and before
  // any notification has been issued.  A correct implementation parks or
  // remains registered; it must not return.
  const auto no_notify_deadline =
    std::chrono::steady_clock::now() + std::chrono::milliseconds(20);

  while(std::chrono::steady_clock::now() < no_notify_deadline) {
    if(phase.load(std::memory_order_seq_cst) >= 3) {
      fail("commit_wait returned without any notification");
    }
    std::this_thread::yield();
  }

  // Now perform the real notification.  The waiter may be in pre-wait,
  // committing, or already parked; all are valid states and must be released.
  predicate.store(true, std::memory_order_seq_cst);
  notify_by_round(notifier, round);

  if(!wait_until_at_least(phase, 3, setup_timeout)) {
    fail("waiter did not return after notification");
  }

  waiter.join();

  if(notifier.num_waiters() != 0) {
    fail("waiter remained committed after returning from commit_wait");
  }
}

}  // namespace

int main() {

  constexpr int max_rounds = 1000;
  const auto suite_deadline =
    std::chrono::steady_clock::now() + std::chrono::seconds(24);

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

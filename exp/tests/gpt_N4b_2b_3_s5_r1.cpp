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

  // The earlier test always notified while the waiter was still a pre-waiter.
  // With the broken commit_wait implementation, that path returns immediately,
  // which is also the correct behaviour for a real pre-wait notification.  The
  // test therefore did not distinguish "properly consumed pre-wait wakeup" from
  // "commit_wait never actually commits/parks".
  //
  // This test first withholds notification and requires the waiter to become a
  // committed waiter.  Only after num_waiters() observes the committed state do
  // we notify.  A correct notifier parks until the notification; the broken one
  // returns from commit_wait before any notification and is detected.

  constexpr int ROUNDS = 200;
  constexpr auto START_TIMEOUT  = milliseconds(2000);
  constexpr auto COMMIT_TIMEOUT = milliseconds(2000);
  constexpr auto RETURN_TIMEOUT = milliseconds(2000);
  constexpr auto EARLY_GUARD    = milliseconds(5);

  const auto global_deadline = steady_clock::now() + seconds(22);

  for(int round = 0; round < ROUNDS; ++round) {
    if(steady_clock::now() > global_deadline) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};
    std::atomic<int> phase {0};
    std::atomic<bool> returned {false};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_acquire)) {
        fail("predicate true before waiter started");
      }

      notifier.prepare_wait(0);

      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        fail("predicate changed before controlled no-notify commit");
      }

      phase.store(1, std::memory_order_release);
      phase.notify_one();

      // No notify has happened yet.  A correct implementation must not return
      // from this call until the main thread later calls notify_one().
      notifier.commit_wait(0);

      returned.store(true, std::memory_order_release);
      returned.notify_one();
    });

    auto deadline = steady_clock::now() + START_TIMEOUT;
    while(phase.load(std::memory_order_acquire) != 1) {
      if(returned.load(std::memory_order_acquire)) {
        fail("commit_wait returned before waiter reached the announced commit point");
      }
      if(steady_clock::now() > deadline) {
        fail("waiter did not reach post-prepare commit point");
      }
      std::this_thread::yield();
    }

    // Deliberately do not notify yet.  Wait until the waiter is really parked
    // as a committed waiter.  The broken implementation returns immediately
    // instead, so returned becomes true before num_waiters() can become 1.
    deadline = steady_clock::now() + COMMIT_TIMEOUT;
    while(notifier.num_waiters() != 1) {
      if(returned.load(std::memory_order_acquire)) {
        fail("commit_wait returned before any notification");
      }
      if(steady_clock::now() > deadline) {
        fail("waiter neither committed nor returned before notification");
      }
      std::this_thread::yield();
    }

    if(returned.load(std::memory_order_acquire)) {
      fail("waiter returned immediately after committing but before notification");
    }

    // Give the race a small extra window: once committed, the waiter should
    // remain blocked until notify_one().
    const auto guard_deadline = steady_clock::now() + EARLY_GUARD;
    while(steady_clock::now() < guard_deadline) {
      if(returned.load(std::memory_order_acquire)) {
        fail("committed waiter returned without notification");
      }
      std::this_thread::yield();
    }

    predicate.store(true, std::memory_order_release);
    notifier.notify_one();

    deadline = steady_clock::now() + RETURN_TIMEOUT;
    while(!returned.load(std::memory_order_acquire)) {
      if(steady_clock::now() > deadline) {
        fail("committed waiter did not return after notify_one");
      }
      std::this_thread::yield();
    }

    waiter.join();

    if(!predicate.load(std::memory_order_acquire)) {
      fail("predicate lost after notification");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter remained committed after notification");
    }
  }

  return 0;
}

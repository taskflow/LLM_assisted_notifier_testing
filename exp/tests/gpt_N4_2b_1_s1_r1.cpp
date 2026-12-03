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

using Clock = std::chrono::steady_clock;

static Clock::time_point min_time(Clock::time_point a, Clock::time_point b) {
  return a < b ? a : b;
}

static void pause_brief(unsigned& spins) {
  if(spins < 1000) {
    ++spins;
    std::this_thread::yield();
  }
  else {
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

static void wait_counter(
  const std::atomic<int>& counter,
  int expected,
  Clock::time_point deadline,
  const char* timeout_reason
) {
  unsigned spins = 0;
  for(;;) {
    const int v = counter.load(std::memory_order_acquire);
    if(v > expected) {
      fail("counter exceeded its expected value");
    }
    if(v == expected) {
      return;
    }
    if(Clock::now() >= deadline) {
      fail(timeout_reason);
    }
    pause_brief(spins);
  }
}

static void wait_returned(
  tf::NonblockingNotifier& notifier,
  const std::atomic<int>& returned,
  int expected,
  Clock::time_point deadline
) {
  unsigned spins = 0;
  for(;;) {
    const int r = returned.load(std::memory_order_acquire);
    if(r > expected) {
      fail("more waiters returned than expected");
    }
    if(r == expected) {
      if(notifier.num_waiters() != 0) {
        fail("notifier still has committed waiters after all waiters returned");
      }
      return;
    }

    // In this test all waiters were notified while they were still pre-waiters.
    // If any of them actually parks as a committed waiter, the pre-wait
    // notification was lost.
    if(notifier.num_waiters() != 0) {
      fail("a pre-wait notification was lost and a waiter parked");
    }

    if(Clock::now() >= deadline) {
      fail("timeout waiting for pre-wait notifications to be observed by commit_wait");
    }
    pause_brief(spins);
  }
}

static void join_all(std::vector<std::thread>& threads) {
  for(auto& t : threads) {
    if(t.joinable()) {
      t.join();
    }
  }
}

static void run_round(int round, Clock::time_point global_deadline) {
  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  constexpr int N = 64;

  tf::NonblockingNotifier notifier(N);

  std::atomic<bool> predicate {false};

  // phase 0: threads have not yet rechecked the predicate
  // phase 1: threads may recheck predicate, then stop just before commit_wait
  // phase 2: threads may call commit_wait
  std::atomic<int> phase {0};

  std::atomic<int> prepared {0};
  std::atomic<int> ready_to_commit {0};
  std::atomic<int> returned {0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(int i = 0; i < N; ++i) {
    const size_t wid = static_cast<size_t>(i);

    threads.emplace_back([&, wid] {
      notifier.prepare_wait(wid);
      prepared.fetch_add(1, std::memory_order_release);

      unsigned spins = 0;
      while(phase.load(std::memory_order_acquire) < 1) {
        pause_brief(spins);
      }

      // This is the required predicate recheck between prepare_wait and
      // commit_wait.  The main thread keeps predicate false until every waiter
      // has completed this recheck and is paused immediately before commit.
      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(wid);
        returned.fetch_add(1, std::memory_order_release);
        return;
      }

      ready_to_commit.fetch_add(1, std::memory_order_release);

      spins = 0;
      while(phase.load(std::memory_order_acquire) < 2) {
        pause_brief(spins);
      }

      notifier.commit_wait(wid);
      returned.fetch_add(1, std::memory_order_release);
    });
  }

  auto deadline = min_time(Clock::now() + std::chrono::seconds(5), global_deadline);

  wait_counter(
    prepared,
    N,
    deadline,
    "timeout waiting for all waiters to enter pre-wait state"
  );

  if(returned.load(std::memory_order_acquire) != 0) {
    fail("a waiter returned before the predicate was made true");
  }

  phase.store(1, std::memory_order_release);

  deadline = min_time(Clock::now() + std::chrono::seconds(5), global_deadline);

  wait_counter(
    ready_to_commit,
    N,
    deadline,
    "timeout waiting for all waiters to reach the commit race window"
  );

  if(returned.load(std::memory_order_acquire) != 0) {
    fail("a waiter returned before notification");
  }

  if(notifier.num_waiters() != 0) {
    fail("a waiter committed before the commit phase was released");
  }

  // All waiters are now in the intended race window:
  //   prepare_wait() done
  //   predicate rechecked and observed false
  //   commit_wait() not yet called
  //
  // This notification must be remembered by the notifier so each subsequent
  // commit_wait returns immediately instead of parking or spinning forever.
  predicate.store(true, std::memory_order_release);
  notifier.notify_all();

  phase.store(2, std::memory_order_release);

  deadline = min_time(Clock::now() + std::chrono::seconds(5), global_deadline);

  wait_returned(
    notifier,
    returned,
    N,
    deadline
  );

  join_all(threads);

  if(returned.load(std::memory_order_acquire) != N) {
    fail("joined with an unexpected number of returned waiters");
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still has committed waiters after join");
  }
}

int main() {
  const auto global_deadline = Clock::now() + std::chrono::seconds(24);
  constexpr int MAX_ROUNDS = 100;

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(Clock::now() + std::chrono::milliseconds(500) >= global_deadline) {
      break;
    }
    run_round(round, global_deadline);
  }

  return 0;
}

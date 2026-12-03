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

template <typename Pred>
void wait_until_or_fail(Clock::time_point deadline, Pred pred, const char* why) {
  unsigned spins = 0;
  while(!pred()) {
    if(Clock::now() >= deadline) {
      fail(why);
    }
    if((++spins & 63u) == 0u) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    else {
      std::this_thread::yield();
    }
  }
}

template <typename Pred>
bool wait_until(Clock::time_point deadline, Pred pred) {
  unsigned spins = 0;
  while(!pred()) {
    if(Clock::now() >= deadline) {
      return false;
    }
    if((++spins & 63u) == 0u) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

void run_round(int round) {
  constexpr size_t W = 24;

  tf::AtomicNotifier notifier(W + 1);

  std::atomic<size_t> prepared {0};
  std::atomic<size_t> committing {0};
  std::atomic<size_t> woke_in_first_phase {0};
  std::atomic<size_t> returned_total {0};

  std::atomic<bool> enter_commit {false};
  std::atomic<int> phase {0};  // 0: setup, 1: after notify_one, 2: cleanup

  std::vector<std::thread> threads;
  threads.reserve(W);

  for(size_t i=0; i<W; ++i) {
    threads.emplace_back([&, i] {
      notifier.prepare_wait(i);

      prepared.fetch_add(1, std::memory_order_seq_cst);

      while(!enter_commit.load(std::memory_order_seq_cst)) {
        std::this_thread::yield();
      }

      committing.fetch_add(1, std::memory_order_seq_cst);

      notifier.commit_wait(i);

      returned_total.fetch_add(1, std::memory_order_seq_cst);

      if(phase.load(std::memory_order_seq_cst) == 1) {
        const auto old = woke_in_first_phase.fetch_add(1, std::memory_order_seq_cst);
        if(old >= 1) {
          fail("notify_one released more than one prepared waiter");
        }
      }
    });
  }

  wait_until_or_fail(
    Clock::now() + std::chrono::seconds(2),
    [&] { return prepared.load(std::memory_order_seq_cst) == W; },
    "not all threads reached prepared waiter state"
  );

  if(notifier.num_waiters() != W) {
    fail("prepared waiter count is wrong");
  }

  // The important part of this test is that notify_one happens while all
  // waiters are registered by prepare_wait, but before they are allowed to
  // enter commit_wait.  A correct implementation must not let this single
  // notification satisfy every waiter that observes the changed epoch later.
  phase.store(1, std::memory_order_seq_cst);
  notifier.notify_one();
  enter_commit.store(true, std::memory_order_seq_cst);

  wait_until_or_fail(
    Clock::now() + std::chrono::seconds(2),
    [&] { return committing.load(std::memory_order_seq_cst) == W; },
    "not all threads reached commit_wait entry point"
  );

  wait_until_or_fail(
    Clock::now() + std::chrono::seconds(2),
    [&] {
      const auto n = woke_in_first_phase.load(std::memory_order_seq_cst);
      if(n > 1) {
        fail("notify_one woke too many waiters");
      }
      return n == 1;
    },
    "notify_one did not wake any waiter"
  );

  // Give incorrectly released waiters a chance to run before cleanup.  On the
  // buggy implementation, the remaining prepared waiters observe the advanced
  // global epoch and return from commit_wait without another notification.
  const auto observe_until = Clock::now() + std::chrono::milliseconds(20);
  while(Clock::now() < observe_until) {
    const auto n = woke_in_first_phase.load(std::memory_order_seq_cst);
    if(n > 1) {
      fail("notify_one released multiple waiters in the prepare/commit race");
    }
    if(returned_total.load(std::memory_order_seq_cst) > 1) {
      fail("more than one waiter returned after a single notify_one");
    }
    std::this_thread::yield();
  }

  if(woke_in_first_phase.load(std::memory_order_seq_cst) != 1) {
    fail("wrong number of first-phase wakeups");
  }

  phase.store(2, std::memory_order_seq_cst);
  notifier.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(returned_total.load(std::memory_order_seq_cst) != W) {
    fail("not all waiters returned after cleanup notify_all");
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still has waiters after all threads joined");
  }
}

int main() {
  const auto stop = Clock::now() + std::chrono::seconds(24);
  constexpr int MAX_ROUNDS = 10000;

  for(int r=0; r<MAX_ROUNDS; ++r) {
    if(Clock::now() >= stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    run_round(r);
  }

  return 0;
}

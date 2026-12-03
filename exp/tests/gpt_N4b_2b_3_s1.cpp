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
  using clock = std::chrono::steady_clock;

  constexpr int ROUNDS = 200;
  constexpr auto PHASE_TIMEOUT = std::chrono::seconds(5);

  const auto global_deadline = clock::now() + std::chrono::seconds(23);

  for(int round = 0; round < ROUNDS; ++round) {

    if(clock::now() >= global_deadline) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(2);

    std::atomic<bool> predicate {false};
    std::atomic<bool> go_commit {false};
    std::atomic<bool> saw_false_after_return {false};

    std::atomic<int> ready_in_window {0};
    std::atomic<int> entered_commit {0};
    std::atomic<int> returned_from_wait {0};

    std::vector<std::thread> waiters;
    waiters.reserve(2);

    for(size_t wid = 0; wid < 2; ++wid) {
      waiters.emplace_back([&, wid] {
        if(!predicate.load(std::memory_order_acquire)) {
          notifier.prepare_wait(wid);

          // This is the required second predicate check.  The main thread waits
          // until both waiters have completed this check while it is still false,
          // then performs notify_one before either waiter is allowed to commit.
          if(predicate.load(std::memory_order_acquire)) {
            notifier.cancel_wait(wid);
          }
          else {
            ready_in_window.fetch_add(1, std::memory_order_acq_rel);

            while(!go_commit.load(std::memory_order_acquire)) {
              std::this_thread::yield();
            }

            entered_commit.fetch_add(1, std::memory_order_acq_rel);
            notifier.commit_wait(wid);
          }
        }

        if(!predicate.load(std::memory_order_acquire)) {
          saw_false_after_return.store(true, std::memory_order_release);
        }

        returned_from_wait.fetch_add(1, std::memory_order_acq_rel);
      });
    }

    auto deadline = clock::now() + PHASE_TIMEOUT;
    while(ready_in_window.load(std::memory_order_acquire) < 2) {
      if(clock::now() >= deadline) {
        fail("waiters did not both reach the prepare_wait/commit_wait window");
      }
      std::this_thread::yield();
    }

    // Both waiters have called prepare_wait and rechecked the predicate while it
    // was false.  Interleave exactly one notification before either can call
    // commit_wait.  A correct notify_one may release one of these pre-waiters,
    // but not both.
    predicate.store(true, std::memory_order_release);
    notifier.notify_one();
    go_commit.store(true, std::memory_order_release);

    deadline = clock::now() + PHASE_TIMEOUT;
    while(entered_commit.load(std::memory_order_acquire) < 2 ||
          returned_from_wait.load(std::memory_order_acquire) < 1) {
      if(clock::now() >= deadline) {
        fail("notify_one during the prepare_wait/commit_wait window released no waiter");
      }
      std::this_thread::yield();
    }

    // Give the second waiter a bounded chance to execute commit_wait.  Before
    // the rescue notification below, observing both waiters return means one
    // notify_one was counted as two wakeups across the transition window.
    for(int spin = 0; spin < 200; ++spin) {
      if(returned_from_wait.load(std::memory_order_acquire) >= 2) {
        fail("notify_one released two pre-waiters during the prepare_wait/commit_wait transition");
      }
      std::this_thread::yield();
    }

    if(returned_from_wait.load(std::memory_order_acquire) != 1) {
      fail("unexpected waiter count before rescue notification");
    }

    // Cleanly release the one waiter that notify_one intentionally did not
    // release, whether it has already committed to the wait stack or is still in
    // the pre-waiter stage.
    notifier.notify_all();

    deadline = clock::now() + PHASE_TIMEOUT;
    while(returned_from_wait.load(std::memory_order_acquire) < 2) {
      if(clock::now() >= deadline) {
        fail("notify_all did not release the remaining waiter after the transition test");
      }
      std::this_thread::yield();
    }

    for(auto& t : waiters) {
      t.join();
    }

    if(saw_false_after_return.load(std::memory_order_acquire)) {
      fail("a waiter returned while the notified predicate was still false");
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier still reports committed waiters after all waiters returned");
    }
  }

  return 0;
}

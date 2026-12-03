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
  using namespace std::chrono_literals;

  // The previous test notified after prepare_wait but before commit_wait.
  // That does not exercise the lost-wake race in this implementation:
  // notify_one performs atomic::notify_one before advancing the epoch, so the
  // dangerous interleaving is when a waiter is already blocked in commit_wait,
  // is woken by the early notify, observes the old value, and goes back to
  // sleep before the notifier advances the epoch.
  //
  // This test keeps waiters persistent and makes each round:
  //   1. publish many waiters,
  //   2. give them time to block in commit_wait,
  //   3. run notify_one while churners repeatedly prepare/cancel extra waiters
  //      to increase the chance that notify_one is delayed between its early
  //      notify and its successful epoch CAS,
  //   4. require at least one waiter to return from notify_one.
  //
  // A correct implementation that advances the epoch before notifying should
  // always release at least one waiter.

  constexpr int WAITERS = 32;
  constexpr int CHURNERS = 16;
  constexpr int MAX_ROUNDS = 5000;

  const auto test_deadline = std::chrono::steady_clock::now() + 24s;

  tf::AtomicNotifier notifier(WAITERS + CHURNERS);

  std::atomic<bool> stop{false};

  std::atomic<int> generation{-1};
  std::atomic<int> ready{0};
  std::atomic<int> done{0};

  std::atomic<bool> churning{false};
  std::atomic<int> churn_in_cs{0};

  std::atomic<int> notify_request{-1};
  std::atomic<int> notify_finished{-1};

  std::vector<std::thread> waiters;
  waiters.reserve(WAITERS);

  for(int i = 0; i < WAITERS; ++i) {
    waiters.emplace_back([&, i] {
      int local_generation = 0;

      while(true) {
        while(generation.load(std::memory_order_acquire) != local_generation) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        notifier.prepare_wait(static_cast<size_t>(i));
        ready.fetch_add(1, std::memory_order_acq_rel);

        notifier.commit_wait(static_cast<size_t>(i));
        done.fetch_add(1, std::memory_order_acq_rel);

        ++local_generation;
      }
    });
  }

  std::vector<std::thread> churners;
  churners.reserve(CHURNERS);

  for(int i = 0; i < CHURNERS; ++i) {
    churners.emplace_back([&, i] {
      const size_t slot = static_cast<size_t>(WAITERS + i);

      while(!stop.load(std::memory_order_acquire)) {
        if(!churning.load(std::memory_order_acquire)) {
          std::this_thread::yield();
          continue;
        }

        churn_in_cs.fetch_add(1, std::memory_order_acq_rel);

        if(churning.load(std::memory_order_acquire)) {
          notifier.prepare_wait(slot);
          notifier.cancel_wait(slot);
        }

        churn_in_cs.fetch_sub(1, std::memory_order_acq_rel);
      }
    });
  }

  std::thread notifier_thread([&] {
    int local_request = 0;

    while(true) {
      while(notify_request.load(std::memory_order_acquire) != local_request) {
        if(stop.load(std::memory_order_acquire)) {
          return;
        }
        std::this_thread::yield();
      }

      if(stop.load(std::memory_order_acquire)) {
        return;
      }

      notifier.notify_one();
      notify_finished.store(local_request, std::memory_order_release);

      ++local_request;
    }
  });

  int completed_rounds = 0;

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() >= test_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    ready.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    generation.store(round, std::memory_order_release);

    const auto ready_deadline = std::chrono::steady_clock::now() + 5s;
    while(ready.load(std::memory_order_acquire) != WAITERS) {
      if(std::chrono::steady_clock::now() >= ready_deadline) {
        fail("waiters did not all reach prepare_wait");
      }
      std::this_thread::yield();
    }

    const auto count_deadline = std::chrono::steady_clock::now() + 1s;
    while(notifier.num_waiters() != static_cast<size_t>(WAITERS)) {
      if(std::chrono::steady_clock::now() >= count_deadline) {
        fail("prepare_wait did not publish the expected waiter count");
      }
      std::this_thread::yield();
    }

    // Let the waiters get past the load in commit_wait and park in atomic::wait.
    std::this_thread::sleep_for(200us);

    // Start prepare/cancel churn before the notifying operation.  This increases
    // the chance that the broken notify_one observes contention between its
    // early atomic::notify_one and its later epoch CAS.
    churning.store(true, std::memory_order_release);
    std::this_thread::sleep_for(50us);

    notify_request.store(round, std::memory_order_release);

    const auto churn_deadline = std::chrono::steady_clock::now() + 500us;
    while(
      notify_finished.load(std::memory_order_acquire) != round &&
      std::chrono::steady_clock::now() < churn_deadline
    ) {
      std::this_thread::yield();
    }

    churning.store(false, std::memory_order_release);

    const auto churn_stop_deadline = std::chrono::steady_clock::now() + 1s;
    while(churn_in_cs.load(std::memory_order_acquire) != 0) {
      if(std::chrono::steady_clock::now() >= churn_stop_deadline) {
        fail("churners did not stop");
      }
      std::this_thread::yield();
    }

    const auto notify_return_deadline = std::chrono::steady_clock::now() + 2s;
    while(notify_finished.load(std::memory_order_acquire) != round) {
      if(std::chrono::steady_clock::now() >= notify_return_deadline) {
        fail("notify_one did not return");
      }
      std::this_thread::yield();
    }

    // Correct behavior: notify_one must make at least one prepared/committed
    // waiter return.  The broken implementation can lose the only notification:
    // the awakened waiter can re-sleep on the old state before the epoch is
    // advanced, and no later notify is issued.
    const auto wake_deadline = std::chrono::steady_clock::now() + 2s;
    while(done.load(std::memory_order_acquire) == 0) {
      if(std::chrono::steady_clock::now() >= wake_deadline) {
        fail("notify_one lost wake: no waiter returned");
      }
      std::this_thread::yield();
    }

    // Clean up the remaining waiters so the next round starts from a valid
    // state.  notify_all in the supplied implementation advances the epoch
    // before notifying, so it is not the race under test.
    notifier.notify_all();

    const auto cleanup_deadline = std::chrono::steady_clock::now() + 5s;
    while(done.load(std::memory_order_acquire) != WAITERS) {
      if(std::chrono::steady_clock::now() >= cleanup_deadline) {
        fail("notify_all cleanup did not release all waiters");
      }
      std::this_thread::yield();
    }

    const auto zero_deadline = std::chrono::steady_clock::now() + 1s;
    while(notifier.num_waiters() != 0) {
      if(std::chrono::steady_clock::now() >= zero_deadline) {
        fail("waiter count did not return to zero after cleanup");
      }
      std::this_thread::yield();
    }

    ++completed_rounds;
  }

  stop.store(true, std::memory_order_release);
  churning.store(false, std::memory_order_release);
  generation.store(completed_rounds, std::memory_order_release);
  notify_request.store(completed_rounds, std::memory_order_release);

  for(auto& t : waiters) {
    t.join();
  }

  for(auto& t : churners) {
    t.join();
  }

  notifier_thread.join();

  if(notifier.num_waiters() != 0) {
    fail("final waiter count is nonzero");
  }

  return 0;
}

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

  // Each round contains many simultaneous predicate/prepare/notify races.
  // Keep the total bounded well below the harness timeout.
  constexpr int PAIRS = 16;
  constexpr int ROUNDS = 128;
  constexpr int TRIALS_PER_ROUND = 64;
  constexpr int TOTAL_TRIALS = ROUNDS * TRIALS_PER_ROUND;
  constexpr auto TIMEOUT = seconds(5);

  tf::AtomicNotifier* notifiers[PAIRS];

  std::atomic<bool> predicate[PAIRS];
  std::atomic<int> waiter_done[PAIRS];
  std::atomic<int> notifier_done[PAIRS];

  for(int i = 0; i < PAIRS; ++i) {
    notifiers[i] = new tf::AtomicNotifier(1);
    predicate[i].store(false, std::memory_order_relaxed);
    waiter_done[i].store(0, std::memory_order_relaxed);
    notifier_done[i].store(0, std::memory_order_relaxed);
  }

  // arm=t lets waiters perform the initial failed predicate check and then
  // pause immediately before prepare_wait. fire=t releases both sides.
  std::atomic<int> arm{0};
  std::atomic<int> fire{0};
  std::atomic<int> ready{0};

  std::vector<std::thread> threads;
  threads.reserve(2 * PAIRS);

  for(int i = 0; i < PAIRS; ++i) {
    threads.emplace_back([&, i] {
      for(int t = 1; t <= TOTAL_TRIALS; ++t) {
        while(arm.load(std::memory_order_acquire) < t) {
          std::this_thread::yield();
        }

        // First predicate check: the waiter believes it must sleep.
        if(predicate[i].load(std::memory_order_relaxed)) {
          fail("predicate was not reset before waiter initial check");
        }

        ready.fetch_add(1, std::memory_order_acq_rel);

        while(fire.load(std::memory_order_acquire) < t) {
          std::this_thread::yield();
        }

        // Add small deterministic jitter to sample more interleavings.
        if(((t + i * 3) & 7) == 0) {
          std::this_thread::yield();
        }

        notifiers[i]->prepare_wait(0);

        if(((t + i * 5) & 15) == 0) {
          std::this_thread::yield();
        }

        // This relaxed predicate load is intentional.  The notifier algorithm
        // is supposed to use its internal fences to prevent both sides from
        // missing each other.
        if(predicate[i].load(std::memory_order_relaxed)) {
          notifiers[i]->cancel_wait(0);
        }
        else {
          notifiers[i]->commit_wait(0);
        }

        waiter_done[i].store(t, std::memory_order_release);
      }
    });
  }

  for(int i = 0; i < PAIRS; ++i) {
    threads.emplace_back([&, i] {
      for(int t = 1; t <= TOTAL_TRIALS; ++t) {
        while(fire.load(std::memory_order_acquire) < t) {
          std::this_thread::yield();
        }

        // More jitter: sometimes notify wins, sometimes prepare wins.
        if(((t + i * 11) & 7) == 1) {
          std::this_thread::yield();
        }

        predicate[i].store(true, std::memory_order_relaxed);

        if(((t + i * 13) & 15) == 2) {
          std::this_thread::yield();
        }

        notifiers[i]->notify_one();
        notifier_done[i].store(t, std::memory_order_release);
      }
    });
  }

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);

    for(int k = 0; k < TRIALS_PER_ROUND; ++k) {
      const int t = round * TRIALS_PER_ROUND + k + 1;

      for(int i = 0; i < PAIRS; ++i) {
        if(notifiers[i]->num_waiters() != 0) {
          fail("waiter count was nonzero before starting a trial");
        }
        predicate[i].store(false, std::memory_order_relaxed);
      }

      ready.store(0, std::memory_order_release);
      arm.store(t, std::memory_order_release);

      auto deadline = steady_clock::now() + TIMEOUT;
      while(ready.load(std::memory_order_acquire) != PAIRS) {
        if(steady_clock::now() >= deadline) {
          fail("waiters did not reach the prepare_wait race point");
        }
        std::this_thread::yield();
      }

      fire.store(t, std::memory_order_release);

      deadline = steady_clock::now() + TIMEOUT;
      for(;;) {
        bool all_done = true;

        for(int i = 0; i < PAIRS; ++i) {
          if(waiter_done[i].load(std::memory_order_acquire) != t ||
             notifier_done[i].load(std::memory_order_acquire) != t) {
            all_done = false;
            break;
          }
        }

        if(all_done) {
          break;
        }

        if(steady_clock::now() >= deadline) {
          fail("waiter blocked: likely missed predicate/notify race");
        }

        std::this_thread::yield();
      }

      for(int i = 0; i < PAIRS; ++i) {
        if(notifiers[i]->num_waiters() != 0) {
          fail("trial completed with a waiter still registered");
        }
      }
    }
  }

  for(auto& t : threads) {
    t.join();
  }

  for(int i = 0; i < PAIRS; ++i) {
    if(notifiers[i]->num_waiters() != 0) {
      fail("final waiter count was nonzero");
    }
    delete notifiers[i];
  }

  return 0;
}

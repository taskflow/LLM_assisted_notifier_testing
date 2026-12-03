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

static inline void busy_pause(unsigned n) {
  for(unsigned i=0; i<n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

static bool wait_for_count_at_least(
  std::atomic<int>& counter,
  int expected,
  Clock::time_point deadline
) {
  while(counter.load(std::memory_order_acquire) < expected) {
    if(Clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

int main() {
  int lanes = static_cast<int>(std::thread::hardware_concurrency());
  if(lanes < 8) {
    lanes = 8;
  }
  if(lanes > 32) {
    lanes = 32;
  }

  constexpr int MAX_ROUNDS = 200000;
  const auto stop_before = Clock::now() + std::chrono::seconds(22);

  std::vector<tf::AtomicNotifier*> notifiers;
  notifiers.reserve(static_cast<size_t>(lanes));

  for(int i=0; i<lanes; ++i) {
    notifiers.push_back(new tf::AtomicNotifier(1));
  }

  auto* predicate = new std::atomic<bool>[static_cast<size_t>(lanes)];

  for(int i=0; i<lanes; ++i) {
    predicate[i].store(false, std::memory_order_relaxed);
  }

  std::atomic<bool> stop {false};
  std::atomic<int> start_round {0};
  std::atomic<int> race_round {0};

  std::atomic<int> checked_count {0};
  std::atomic<int> waiter_done_count {0};
  std::atomic<int> notifier_done_count {0};

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(2*lanes));

  for(int lane=0; lane<lanes; ++lane) {
    threads.emplace_back([&, lane] {
      tf::AtomicNotifier& notifier = *notifiers[static_cast<size_t>(lane)];

      for(int round=1; round<=MAX_ROUNDS; ++round) {
        while(!stop.load(std::memory_order_acquire) &&
              start_round.load(std::memory_order_acquire) < round) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        // The notifier for this round has not been released yet, so a correct
        // harness state requires the predicate to still be false here.
        if(predicate[lane].load(std::memory_order_relaxed)) {
          fail("predicate was true before the notifier was released");
        }

        checked_count.fetch_add(1, std::memory_order_acq_rel);

        while(!stop.load(std::memory_order_acquire) &&
              race_round.load(std::memory_order_acquire) < round) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        const unsigned mix =
          static_cast<unsigned>(round * 1103515245u) ^
          static_cast<unsigned>((lane + 1) * 2654435761u);

        busy_pause(mix & 7u);

        // Correct usage pattern:
        //
        //   if(!predicate) {
        //     prepare_wait();
        //     if(predicate) cancel_wait();
        //     else commit_wait();
        //   }
        //
        // The predicate operations are intentionally relaxed.  The notifier's
        // prepare/notify fences are what must prevent the lost wakeup.
        notifier.prepare_wait(0);

        if(predicate[lane].load(std::memory_order_relaxed)) {
          notifier.cancel_wait(0);
        }
        else {
          notifier.commit_wait(0);

          if(!predicate[lane].load(std::memory_order_relaxed)) {
            fail("commit_wait returned while the predicate was still false");
          }
        }

        waiter_done_count.fetch_add(1, std::memory_order_acq_rel);
      }
    });

    threads.emplace_back([&, lane] {
      tf::AtomicNotifier& notifier = *notifiers[static_cast<size_t>(lane)];

      for(int round=1; round<=MAX_ROUNDS; ++round) {
        while(!stop.load(std::memory_order_acquire) &&
              race_round.load(std::memory_order_acquire) < round) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        const unsigned mix =
          static_cast<unsigned>(round * 2246822519u) ^
          static_cast<unsigned>((lane + 3) * 3266489917u);

        busy_pause((mix >> 3) & 7u);

        predicate[lane].store(true, std::memory_order_relaxed);
        notifier.notify_one();

        notifier_done_count.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  int completed_rounds = 0;

  for(int round=1; round<=MAX_ROUNDS; ++round) {
    if(Clock::now() + std::chrono::seconds(3) > stop_before) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(int lane=0; lane<lanes; ++lane) {
      if(notifiers[static_cast<size_t>(lane)]->num_waiters() != 0) {
        fail("waiter count was nonzero at start of round");
      }
      predicate[lane].store(false, std::memory_order_relaxed);
    }

    start_round.store(round, std::memory_order_release);

    if(!wait_for_count_at_least(
         checked_count,
         lanes * round,
         Clock::now() + std::chrono::seconds(2))) {
      fail("timeout while waiting for waiters to reach the race point");
    }

    // Release waiters and notifiers at the same time.  This is the important
    // part: notify_one may run concurrently with prepare_wait and the waiter's
    // predicate recheck.
    race_round.store(round, std::memory_order_release);

    if(!wait_for_count_at_least(
         notifier_done_count,
         lanes * round,
         Clock::now() + std::chrono::seconds(2))) {
      fail("timeout while waiting for notifier threads");
    }

    if(!wait_for_count_at_least(
         waiter_done_count,
         lanes * round,
         Clock::now() + std::chrono::seconds(2))) {
      fail("notify_one lost a wakeup; waiter remained blocked");
    }

    for(int lane=0; lane<lanes; ++lane) {
      if(notifiers[static_cast<size_t>(lane)]->num_waiters() != 0) {
        fail("waiter count was nonzero after completed round");
      }
    }

    completed_rounds = round;
  }

  stop.store(true, std::memory_order_release);
  start_round.store(MAX_ROUNDS + 1, std::memory_order_release);
  race_round.store(MAX_ROUNDS + 1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  for(int lane=0; lane<lanes; ++lane) {
    if(notifiers[static_cast<size_t>(lane)]->num_waiters() != 0) {
      fail("waiter count was nonzero before shutdown");
    }
  }

  for(auto* notifier : notifiers) {
    delete notifier;
  }

  delete [] predicate;

  (void)completed_rounds;
  return 0;
}

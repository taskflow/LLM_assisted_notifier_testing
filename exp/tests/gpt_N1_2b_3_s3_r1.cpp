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

  constexpr int ROUNDS = 5000;
  constexpr auto PER_PHASE_TIMEOUT = milliseconds(1000);
  constexpr auto TOTAL_TIMEOUT = seconds(22);

  unsigned hc = std::thread::hardware_concurrency();
  size_t SLOTS = hc ? static_cast<size_t>(hc) * 2u : 16u;
  if(SLOTS < 8u) {
    SLOTS = 8u;
  }
  if(SLOTS > 64u) {
    SLOTS = 64u;
  }

  std::vector<tf::NonblockingNotifier*> notifiers;
  notifiers.reserve(SLOTS);
  for(size_t i = 0; i < SLOTS; ++i) {
    notifiers.push_back(new tf::NonblockingNotifier(1));
  }

  std::vector<std::atomic<int>> predicate_epoch(SLOTS);
  std::vector<std::atomic<int>> in_window_epoch(SLOTS);
  std::vector<std::atomic<int>> go_epoch(SLOTS);
  std::vector<std::atomic<int>> finished_epoch(SLOTS);

  for(size_t i = 0; i < SLOTS; ++i) {
    predicate_epoch[i].store(0, std::memory_order_relaxed);
    in_window_epoch[i].store(0, std::memory_order_relaxed);
    go_epoch[i].store(0, std::memory_order_relaxed);
    finished_epoch[i].store(0, std::memory_order_relaxed);
  }

  std::atomic<int> start_round{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> waiters;
  waiters.reserve(SLOTS);

  for(size_t i = 0; i < SLOTS; ++i) {
    waiters.emplace_back([&, i] {
      tf::NonblockingNotifier& notifier = *notifiers[i];

      for(int r = 1; r <= ROUNDS; ++r) {
        while(start_round.load(std::memory_order_relaxed) < r) {
          if(stop.load(std::memory_order_relaxed)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_relaxed)) {
          return;
        }

        // The generation predicate must still be false for this round.
        if(predicate_epoch[i].load(std::memory_order_acquire) >= r) {
          fail("predicate was true before prepare_wait");
        }

        notifier.prepare_wait(0);

        // Required protocol re-check.  The main thread does not publish the
        // predicate for this slot until after observing in_window_epoch == r.
        if(predicate_epoch[i].load(std::memory_order_acquire) >= r) {
          notifier.cancel_wait(0);
          fail("predicate became true before targeted prepare/commit window");
        }

        // Deliberately relaxed: this is only a scheduling hint for the test.
        // It must not create a release/acquire edge that orders prepare_wait()
        // before notify_one(), because that would hide the race.
        in_window_epoch[i].store(r, std::memory_order_relaxed);

        while(go_epoch[i].load(std::memory_order_relaxed) < r) {
          if(stop.load(std::memory_order_relaxed)) {
            // We are prepared; the main thread only sets stop between rounds,
            // so reaching this path would indicate a broken test protocol.
            fail("stopped while waiter was prepared");
          }
          std::this_thread::yield();
        }

        // If notify_one consumed the pre-waiter correctly, this must return
        // immediately rather than committing and parking.
        notifier.commit_wait(0);

        finished_epoch[i].store(r, std::memory_order_relaxed);
      }
    });
  }

  const auto test_begin = steady_clock::now();

  int completed_rounds = 0;

  for(int r = 1; r <= ROUNDS; ++r) {
    if(steady_clock::now() - test_begin > TOTAL_TIMEOUT) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    // Deliberately relaxed.  The test harness must not add synchronization
    // strong enough to make the notifier implementation appear correct.
    start_round.store(r, std::memory_order_relaxed);

    {
      const auto deadline = steady_clock::now() + PER_PHASE_TIMEOUT;
      for(;;) {
        bool all_in_window = true;
        for(size_t i = 0; i < SLOTS; ++i) {
          if(in_window_epoch[i].load(std::memory_order_relaxed) != r) {
            all_in_window = false;
            break;
          }
        }

        if(all_in_window) {
          break;
        }

        if(steady_clock::now() > deadline) {
          fail("waiter did not reach prepare_wait/commit_wait window");
        }

        std::this_thread::yield();
      }
    }

    // Notify every independent waiter while it is in the targeted window:
    // after prepare_wait and after the predicate re-check, but before
    // commit_wait.  Correct code must advance the epoch so commit_wait does
    // not park.
    for(size_t i = 0; i < SLOTS; ++i) {
      predicate_epoch[i].store(r, std::memory_order_release);
      notifiers[i]->notify_one();
    }

    // Deliberately relaxed; using release/acquire here would again add an
    // ordering edge from the notifier thread to the waiter thread.
    for(size_t i = 0; i < SLOTS; ++i) {
      go_epoch[i].store(r, std::memory_order_relaxed);
    }

    {
      const auto deadline = steady_clock::now() + PER_PHASE_TIMEOUT;
      for(;;) {
        bool all_finished = true;
        for(size_t i = 0; i < SLOTS; ++i) {
          if(finished_epoch[i].load(std::memory_order_relaxed) != r) {
            all_finished = false;
            break;
          }
        }

        if(all_finished) {
          break;
        }

        if(steady_clock::now() > deadline) {
          fail("lost wake-up: commit_wait parked despite notify_one during pre-wait");
        }

        std::this_thread::yield();
      }
    }

    for(size_t i = 0; i < SLOTS; ++i) {
      if(notifiers[i]->num_waiters() != 0) {
        fail("notifier reports a committed waiter after pre-wait notification");
      }
    }

    completed_rounds = r;
  }

  stop.store(true, std::memory_order_relaxed);
  start_round.store(ROUNDS + 1, std::memory_order_relaxed);

  for(auto& t : waiters) {
    t.join();
  }

  for(size_t i = 0; i < SLOTS; ++i) {
    if(notifiers[i]->num_waiters() != 0) {
      fail("notifier has waiters at end of test");
    }
  }

  for(auto* n : notifiers) {
    delete n;
  }

  (void)completed_rounds;
  return 0;
}

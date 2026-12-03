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

#include <memory>

struct alignas(64) Flag {
  std::atomic<int> value{0};
};

int main() {
  // Many independent one-waiter notifiers give many chances per round to hit
  // the Dekker-style race:
  //
  //   waiter:   prepare_wait(); load(predicate); commit_wait();
  //   notifier: store(predicate); notify_one();
  //
  // The previous test synchronized until all waiters were already visible in
  // the notifier before notifying, which avoids this race almost completely.
  constexpr size_t PAIRS = 64;
  constexpr int MAX_ROUNDS = 1000000;

  const auto global_deadline =
    std::chrono::steady_clock::now() + std::chrono::seconds(22);

  std::vector<std::unique_ptr<tf::AtomicNotifier>> notifiers;
  notifiers.reserve(PAIRS);
  for(size_t i=0; i<PAIRS; ++i) {
    notifiers.emplace_back(std::make_unique<tf::AtomicNotifier>(1));
  }

  std::vector<Flag> predicates(PAIRS);

  std::atomic<int> current_round{-1};
  std::atomic<bool> stop{false};

  std::atomic<size_t> waiters_ready{0};
  std::atomic<size_t> notifiers_ready{0};

  std::atomic<size_t> done{0};
  std::atomic<size_t> notified{0};

  std::vector<std::thread> threads;
  threads.reserve(2 * PAIRS);

  for(size_t i=0; i<PAIRS; ++i) {
    threads.emplace_back([&, i] {
      waiters_ready.fetch_add(1, std::memory_order_acq_rel);

      for(int r=0; r<MAX_ROUNDS; ++r) {
        while(current_round.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        // Canonical notifier usage: check the predicate, prepare to wait,
        // recheck the predicate, then either cancel or commit.
        if(predicates[i].value.load(std::memory_order_acquire) == 0) {
          notifiers[i]->prepare_wait(0);

          if(predicates[i].value.load(std::memory_order_acquire) != 0) {
            notifiers[i]->cancel_wait(0);
          }
          else {
            notifiers[i]->commit_wait(0);
          }
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  for(size_t i=0; i<PAIRS; ++i) {
    threads.emplace_back([&, i] {
      notifiers_ready.fetch_add(1, std::memory_order_acq_rel);

      for(int r=0; r<MAX_ROUNDS; ++r) {
        while(current_round.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        // Race directly against the waiter's prepare_wait/recheck sequence.
        predicates[i].value.store(1, std::memory_order_release);
        notifiers[i]->notify_one();

        notified.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  auto total_waiters = [&] {
    size_t n = 0;
    for(size_t i=0; i<PAIRS; ++i) {
      n += notifiers[i]->num_waiters();
    }
    return n;
  };

  while(waiters_ready.load(std::memory_order_acquire) != PAIRS ||
        notifiers_ready.load(std::memory_order_acquire) != PAIRS) {
    std::this_thread::yield();
  }

  int round = 0;

  for(; round<MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(size_t i=0; i<PAIRS; ++i) {
      predicates[i].value.store(0, std::memory_order_release);
    }

    done.store(0, std::memory_order_release);
    notified.store(0, std::memory_order_release);

    current_round.store(round, std::memory_order_release);

    bool all_notified_seen = false;
    auto all_notified_time = std::chrono::steady_clock::now();
    const auto round_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);

    while(true) {
      const size_t d = done.load(std::memory_order_acquire);
      const size_t n = notified.load(std::memory_order_acquire);

      if(d == PAIRS && n == PAIRS) {
        break;
      }

      const auto now = std::chrono::steady_clock::now();

      if(n == PAIRS) {
        if(!all_notified_seen) {
          all_notified_seen = true;
          all_notified_time = now;
        }

        // Once every notifier has executed store(predicate=true)+notify_one(),
        // a remaining registered waiter means the waiter missed the predicate
        // and the notifier missed the waiter.  Give the implementation and the
        // scheduler a generous grace period before declaring the lost wake.
        if(now - all_notified_time > std::chrono::seconds(1)) {
          if(total_waiters() != 0) {
            fail("lost wakeup in prepare_wait/predicate/notify_one race");
          }
        }
      }

      if(now >= round_deadline) {
        if(n == PAIRS && total_waiters() != 0) {
          fail("lost wakeup: all notifications issued but waiter remained parked");
        }
        fail("round did not complete in time");
      }

      std::this_thread::yield();
    }

    if(total_waiters() != 0) {
      fail("waiter count did not return to zero after completed round");
    }
  }

  stop.store(true, std::memory_order_release);
  current_round.store(round + 1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

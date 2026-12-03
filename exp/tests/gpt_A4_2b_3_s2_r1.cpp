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
  using Clock = std::chrono::steady_clock;

  constexpr int LANES = 8;
  constexpr int ROUNDS = 10000;
  constexpr auto PER_ROUND_LIMIT = std::chrono::seconds(2);

  const auto global_deadline = Clock::now() + std::chrono::seconds(23);

  tf::AtomicNotifier* notifiers[LANES];
  for(int i = 0; i < LANES; ++i) {
    notifiers[i] = new tf::AtomicNotifier(1);
  }

  std::atomic<bool> predicates[LANES];
  for(int i = 0; i < LANES; ++i) {
    predicates[i].store(false, std::memory_order_relaxed);
  }

  std::atomic<int> start_round{0};
  std::atomic<int> release_round{0};
  std::atomic<bool> stop{false};

  std::atomic<int> ready_waiters{0};
  std::atomic<int> done_waiters{0};
  std::atomic<int> done_notifiers{0};

  auto spin_until = [&](auto&& pred, const char* why) {
    const auto deadline = Clock::now() + PER_ROUND_LIMIT;
    while(!pred()) {
      const auto now = Clock::now();
      if(now >= deadline || now >= global_deadline) {
        fail(why);
      }
      std::this_thread::yield();
    }
  };

  auto jitter = [](unsigned x) {
    const unsigned n = x & 15u;
    for(unsigned i = 0; i < n; ++i) {
      std::this_thread::yield();
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(2 * LANES);

  for(int lane = 0; lane < LANES; ++lane) {
    threads.emplace_back([&, lane] {
      for(int round = 1; round <= ROUNDS; ++round) {
        while(start_round.load(std::memory_order_acquire) < round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }
        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        notifiers[lane]->prepare_wait(0);

        if(predicates[lane].load(std::memory_order_acquire)) {
          notifiers[lane]->cancel_wait(0);
          fail("predicate became true before the controlled notifier call");
        }

        ready_waiters.fetch_add(1, std::memory_order_release);

        while(release_round.load(std::memory_order_acquire) < round) {
          std::this_thread::yield();
        }

        jitter(static_cast<unsigned>(round * 1103515245u + lane * 12345u));

        notifiers[lane]->commit_wait(0);

        if(!predicates[lane].load(std::memory_order_acquire)) {
          fail("commit_wait returned before the notifying thread set the predicate");
        }

        done_waiters.fetch_add(1, std::memory_order_release);
      }
    });

    threads.emplace_back([&, lane] {
      for(int round = 1; round <= ROUNDS; ++round) {
        while(start_round.load(std::memory_order_acquire) < round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }
        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        while(ready_waiters.load(std::memory_order_acquire) < LANES) {
          std::this_thread::yield();
        }

        while(release_round.load(std::memory_order_acquire) < round) {
          std::this_thread::yield();
        }

        jitter(static_cast<unsigned>(round * 2654435761u + lane * 1013904223u));

        predicates[lane].store(true, std::memory_order_release);
        notifiers[lane]->notify_one();

        done_notifiers.fetch_add(1, std::memory_order_release);
      }
    });
  }

  int completed = 0;

  for(int round = 1; round <= ROUNDS; ++round) {
    if(Clock::now() + PER_ROUND_LIMIT >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(int lane = 0; lane < LANES; ++lane) {
      predicates[lane].store(false, std::memory_order_release);
    }

    ready_waiters.store(0, std::memory_order_release);
    done_waiters.store(0, std::memory_order_release);
    done_notifiers.store(0, std::memory_order_release);

    start_round.store(round, std::memory_order_release);

    spin_until(
      [&] { return ready_waiters.load(std::memory_order_acquire) == LANES; },
      "waiters did not reach the prepare_wait-to-commit_wait window"
    );

    release_round.store(round, std::memory_order_release);

    spin_until(
      [&] { return done_notifiers.load(std::memory_order_acquire) == LANES; },
      "notifying threads did not complete"
    );

    spin_until(
      [&] { return done_waiters.load(std::memory_order_acquire) == LANES; },
      "commit_wait blocked after notify_one raced with the commit path"
    );

    for(int lane = 0; lane < LANES; ++lane) {
      if(notifiers[lane]->num_waiters() != 0) {
        fail("commit_wait returned without unregistering the waiter");
      }
    }

    completed = round;
  }

  (void)completed;

  stop.store(true, std::memory_order_release);
  start_round.store(ROUNDS + 1, std::memory_order_release);
  release_round.store(ROUNDS + 1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

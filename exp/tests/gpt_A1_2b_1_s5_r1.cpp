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

#include <array>

namespace {

using Clock = std::chrono::steady_clock;

constexpr unsigned NUM_PAIRS = 32;
constexpr unsigned MAX_ROUNDS = 1000000;

struct Pair {
  tf::AtomicNotifier notifier;

  alignas(64) std::atomic<unsigned> predicate;
  alignas(64) std::atomic<unsigned> stage;
  alignas(64) std::atomic<unsigned> waiter_done;
  alignas(64) std::atomic<unsigned> notifier_done;

  Pair() :
    notifier(1),
    predicate(0),
    stage(0),
    waiter_done(0),
    notifier_done(0) {
  }
};

void spin_until_round(
  const std::atomic<unsigned>& current_round,
  const std::atomic<unsigned>& stop,
  unsigned expected
) {
  unsigned spins = 0;
  while(!stop.load(std::memory_order_acquire) &&
        current_round.load(std::memory_order_acquire) < expected) {
    if(spins++ < 1000) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
  }
}

}  // namespace

int main() {

  std::array<Pair, NUM_PAIRS> pairs;

  std::atomic<unsigned> current_round {0};
  std::atomic<unsigned> stop {0};

  std::vector<std::thread> threads;
  threads.reserve(NUM_PAIRS * 2);

  for(unsigned i=0; i<NUM_PAIRS; ++i) {

    threads.emplace_back([&, i] {
      for(unsigned round=1; round<=MAX_ROUNDS; ++round) {

        spin_until_round(current_round, stop, round);
        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        Pair& p = pairs[i];

        // Correct usage pattern:
        //
        //   if(predicate) return;
        //   prepare_wait();
        //   if(predicate) cancel_wait();
        //   else commit_wait();
        //
        // The bug in the mutated notifier is that prepare_wait does not issue
        // the required seq_cst fence.  Therefore the notifier can miss the
        // waiter-count increment while this waiter also misses the predicate
        // store, causing a lost wakeup.
        if(p.predicate.load(std::memory_order_relaxed) == 0) {

          // Tell the paired notifier to publish the predicate and notify as
          // close as possible to our prepare_wait path.  This intentionally
          // creates the Dekker race; it is not a synchronization edge for the
          // predicate itself.
          p.stage.store(1, std::memory_order_relaxed);

          p.notifier.prepare_wait(0);

          if(p.predicate.load(std::memory_order_relaxed) != 0) {
            p.notifier.cancel_wait(0);
          }
          else {
            p.notifier.commit_wait(0);
          }
        }

        p.waiter_done.store(1, std::memory_order_release);
      }
    });

    threads.emplace_back([&, i] {
      for(unsigned round=1; round<=MAX_ROUNDS; ++round) {

        spin_until_round(current_round, stop, round);
        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        Pair& p = pairs[i];

        unsigned spins = 0;
        while(!stop.load(std::memory_order_acquire) &&
              p.stage.load(std::memory_order_relaxed) == 0) {
          if(spins++ < 1000) {
            std::this_thread::yield();
          }
          else {
            std::this_thread::sleep_for(std::chrono::microseconds(20));
          }
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        p.predicate.store(1, std::memory_order_relaxed);
        p.notifier.notify_one();

        p.notifier_done.store(1, std::memory_order_release);
      }
    });
  }

  const auto stop_time = Clock::now() + std::chrono::seconds(22);

  for(unsigned round=1; round<=MAX_ROUNDS; ++round) {

    if(Clock::now() >= stop_time) {
      break;
    }

    std::fprintf(stderr, "ROUND %u\n", round);
    std::fflush(stderr);

    for(auto& p : pairs) {
      if(p.notifier.num_waiters() != 0) {
        fail("notifier still has waiters at start of round");
      }

      p.predicate.store(0, std::memory_order_relaxed);
      p.stage.store(0, std::memory_order_relaxed);
      p.waiter_done.store(0, std::memory_order_relaxed);
      p.notifier_done.store(0, std::memory_order_relaxed);
    }

    current_round.store(round, std::memory_order_release);

    const auto deadline = Clock::now() + std::chrono::seconds(2);

    while(true) {
      bool all_done = true;

      for(auto& p : pairs) {
        if(p.waiter_done.load(std::memory_order_acquire) == 0 ||
           p.notifier_done.load(std::memory_order_acquire) == 0) {
          all_done = false;
          break;
        }
      }

      if(all_done) {
        break;
      }

      if(Clock::now() >= deadline) {
        for(unsigned i=0; i<NUM_PAIRS; ++i) {
          if(pairs[i].waiter_done.load(std::memory_order_acquire) == 0) {
            std::fprintf(
              stderr,
              "pair %u stuck: stage=%u predicate=%u waiters=%zu notifier_done=%u\n",
              i,
              pairs[i].stage.load(std::memory_order_relaxed),
              pairs[i].predicate.load(std::memory_order_relaxed),
              pairs[i].notifier.num_waiters(),
              pairs[i].notifier_done.load(std::memory_order_relaxed)
            );
            break;
          }
        }
        fail("lost wakeup in predicate/prepare_wait race");
      }

      std::this_thread::yield();
    }

    for(auto& p : pairs) {
      if(p.notifier.num_waiters() != 0) {
        fail("round completed but notifier still has waiters");
      }
    }
  }

  stop.store(1, std::memory_order_release);
  current_round.fetch_add(1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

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

namespace {

using clock_type = std::chrono::steady_clock;

inline void burn(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

struct Pair {
  Pair() : notifier(new tf::NonblockingNotifier(1)) {}

  std::unique_ptr<tf::NonblockingNotifier> notifier;

  std::atomic<bool> predicate {false};

  std::atomic<int> waiter_ready {0};
  std::atomic<int> notifier_ready {0};
  std::atomic<int> waiter_done {0};
  std::atomic<int> notifier_done {0};
};

}  // namespace

int main() {
  using namespace std::chrono_literals;

  constexpr int PAIRS = 64;
  constexpr int MAX_ROUNDS = 1000000;

  const auto global_stop = clock_type::now() + 23s;

  std::vector<std::unique_ptr<Pair>> pairs;
  pairs.reserve(PAIRS);
  for(int i = 0; i < PAIRS; ++i) {
    pairs.emplace_back(new Pair);
  }

  std::atomic<int> command {0};
  std::atomic<int> start {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> threads;
  threads.reserve(PAIRS * 2);

  for(int i = 0; i < PAIRS; ++i) {
    Pair* p = pairs[i].get();

    threads.emplace_back([&, p, i] {
      for(int round = 1; round <= MAX_ROUNDS; ++round) {
        while(command.load(std::memory_order_acquire) < round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // This is the first user-side predicate check.  It is intentionally
        // before the start barrier, so the notifier's store is known to happen
        // after this check, but not ordered with prepare_wait or the recheck.
        if(p->predicate.load(std::memory_order_acquire)) {
          fail("predicate was true before the round started");
        }

        p->waiter_ready.store(round, std::memory_order_release);

        while(start.load(std::memory_order_acquire) < round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          burn(8);
        }

        const unsigned h =
          static_cast<unsigned>(round * 1103515245u + i * 12345u);
        burn((h >> 16) & 0x7f);
        if((h & 0x3f) == 0) {
          std::this_thread::yield();
        }

        p->notifier->prepare_wait(0);

        if(p->predicate.load(std::memory_order_acquire)) {
          p->notifier->cancel_wait(0);
        }
        else {
          p->notifier->commit_wait(0);
        }

        if(!p->predicate.load(std::memory_order_acquire)) {
          fail("waiter returned while predicate was still false");
        }

        p->waiter_done.store(round, std::memory_order_release);
      }
    });

    threads.emplace_back([&, p, i] {
      for(int round = 1; round <= MAX_ROUNDS; ++round) {
        while(command.load(std::memory_order_acquire) < round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        p->notifier_ready.store(round, std::memory_order_release);

        while(start.load(std::memory_order_acquire) < round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          burn(8);
        }

        const unsigned h =
          static_cast<unsigned>(round * 1664525u + i * 1013904223u);
        burn((h >> 16) & 0x7f);
        if((h & 0x3f) == 1) {
          std::this_thread::yield();
        }

        p->predicate.store(true, std::memory_order_release);
        p->notifier->notify_one();

        p->notifier_done.store(round, std::memory_order_release);
      }
    });
  }

  int completed_rounds = 0;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(clock_type::now() + 3s >= global_stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(auto& p : pairs) {
      p->predicate.store(false, std::memory_order_release);
    }

    command.store(round, std::memory_order_release);

    const auto ready_deadline = clock_type::now() + 5s;
    for(;;) {
      bool all_ready = true;
      for(auto& p : pairs) {
        if(p->waiter_ready.load(std::memory_order_acquire) < round ||
           p->notifier_ready.load(std::memory_order_acquire) < round) {
          all_ready = false;
          break;
        }
      }

      if(all_ready) {
        break;
      }

      if(clock_type::now() > ready_deadline) {
        fail("worker did not become ready for the round");
      }

      std::this_thread::yield();
    }

    start.store(round, std::memory_order_release);

    const auto done_deadline = clock_type::now() + 8s;
    for(;;) {
      bool all_done = true;
      for(auto& p : pairs) {
        if(p->waiter_done.load(std::memory_order_acquire) < round ||
           p->notifier_done.load(std::memory_order_acquire) < round) {
          all_done = false;
          break;
        }
      }

      if(all_done) {
        break;
      }

      if(clock_type::now() > done_deadline) {
        int stuck_waiters = 0;
        int stuck_notifiers = 0;

        for(auto& p : pairs) {
          if(p->waiter_done.load(std::memory_order_acquire) < round) {
            ++stuck_waiters;
          }
          if(p->notifier_done.load(std::memory_order_acquire) < round) {
            ++stuck_notifiers;
          }
        }

        // Cleanup attempt; fail exits immediately afterwards, but this makes
        // the diagnosis less dependent on whether the stuck waiter is already
        // committed or still in the pre-wait stage.
        for(auto& p : pairs) {
          p->predicate.store(true, std::memory_order_release);
          p->notifier->notify_all();
        }

        std::this_thread::sleep_for(50ms);

        if(stuck_waiters != 0 && stuck_notifiers == 0) {
          fail("lost wakeup: notify_one completed but a waiter remained asleep");
        }
        if(stuck_waiters != 0) {
          fail("round timed out with at least one stuck waiter");
        }
        fail("notify_one did not complete");
      }

      std::this_thread::yield();
    }

    for(auto& p : pairs) {
      if(p->notifier->num_waiters() != 0) {
        fail("notifier reports a committed waiter after a completed round");
      }
    }

    completed_rounds = round;
  }

  stop.store(true, std::memory_order_release);
  command.store(MAX_ROUNDS + 1, std::memory_order_release);
  start.store(MAX_ROUNDS + 1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  (void)completed_rounds;
  return 0;
}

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

#include <algorithm>
#include <memory>

using Clock = std::chrono::steady_clock;

static inline void small_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_acq_rel);
  }
}

struct PairState {
  tf::AtomicNotifier notifier;
  std::atomic<int> predicate {0};

  // 0 = idle/not in commit, 2 = waiter is in commit_wait, 3 = waiter completed
  std::atomic<int> waiter_stage {0};

  // 0 = notify not yet completed in this attempt, 1 = notify_one completed
  std::atomic<int> notifier_stage {0};

  std::atomic<int> attempt {0};

  std::atomic<unsigned> start_count {0};
  std::atomic<unsigned> start_gen {0};
  std::atomic<unsigned> end_count {0};
  std::atomic<unsigned> end_gen {0};

  PairState() : notifier(1) {}
};

static inline void two_thread_barrier(
  std::atomic<unsigned>& count,
  std::atomic<unsigned>& gen
) {
  const unsigned g = gen.load(std::memory_order_acquire);
  const unsigned old = count.fetch_add(1, std::memory_order_acq_rel);

  if(old > 1u) {
    fail("internal test barrier overrun");
  }

  if((old & 1u) == 1u) {
    count.store(0, std::memory_order_release);
    gen.store(g + 1u, std::memory_order_release);
  }
  else {
    unsigned spins = 0;
    while(gen.load(std::memory_order_acquire) == g) {
      if((++spins & 1023u) == 0u) {
        std::this_thread::yield();
      }
      else {
        small_delay(8);
      }
    }
  }
}

int main() {
  constexpr int ATTEMPTS_PER_ROUND = 256;
  constexpr int MAX_ROUNDS = 1000000;

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) {
    hw = 8;
  }

  const int pair_count = std::clamp<int>(static_cast<int>(hw), 4, 24);
  const int thread_count = pair_count * 2;

  std::fprintf(
    stderr,
    "CONFIG pairs=%d threads=%d attempts_per_round=%d\n",
    pair_count,
    thread_count,
    ATTEMPTS_PER_ROUND
  );
  std::fflush(stderr);

  std::vector<std::unique_ptr<PairState>> pairs;
  pairs.reserve(pair_count);
  for(int i = 0; i < pair_count; ++i) {
    pairs.emplace_back(std::make_unique<PairState>());
  }

  std::atomic<int> current_round {0};
  std::atomic<int> ready {0};
  std::atomic<int> finished {0};

  std::vector<std::thread> threads;
  threads.reserve(thread_count);

  for(int id = 0; id < pair_count; ++id) {
    PairState* p = pairs[id].get();

    threads.emplace_back([&, id, p] {
      ready.fetch_add(1, std::memory_order_release);

      int seen_round = 0;
      for(;;) {
        int r;
        while((r = current_round.load(std::memory_order_acquire)) == seen_round) {
          if(r < 0) {
            return;
          }
          std::this_thread::yield();
        }

        if(r < 0) {
          return;
        }
        seen_round = r;

        for(int k = 0; k < ATTEMPTS_PER_ROUND; ++k) {
          two_thread_barrier(p->start_count, p->start_gen);

          // The predicate was reset to false before the start barrier.  Go
          // directly into the prepared state to put the waiter's state update
          // as close as possible to the notifier's predicate store.
          p->notifier.prepare_wait(0);

          if(p->predicate.load(std::memory_order_relaxed)) {
            p->notifier.cancel_wait(0);
            p->waiter_stage.store(3, std::memory_order_release);
          }
          else {
            p->waiter_stage.store(2, std::memory_order_release);
            p->notifier.commit_wait(0);
            p->waiter_stage.store(3, std::memory_order_release);
          }

          two_thread_barrier(p->end_count, p->end_gen);
        }

        finished.fetch_add(1, std::memory_order_release);
      }
    });

    threads.emplace_back([&, id, p] {
      ready.fetch_add(1, std::memory_order_release);

      int seen_round = 0;
      for(;;) {
        int r;
        while((r = current_round.load(std::memory_order_acquire)) == seen_round) {
          if(r < 0) {
            return;
          }
          std::this_thread::yield();
        }

        if(r < 0) {
          return;
        }
        seen_round = r;

        for(int k = 0; k < ATTEMPTS_PER_ROUND; ++k) {
          p->predicate.store(0, std::memory_order_relaxed);
          p->waiter_stage.store(0, std::memory_order_relaxed);
          p->notifier_stage.store(0, std::memory_order_relaxed);
          p->attempt.store(r * ATTEMPTS_PER_ROUND + k, std::memory_order_relaxed);

          two_thread_barrier(p->start_count, p->start_gen);

          // Vary a very small delay so different pairs hit slightly different
          // alignments around the critical store/load window.
          const unsigned d =
            static_cast<unsigned>((k * 13 + id * 17 + r * 7) & 15);
          small_delay(d * 8);

          p->predicate.store(1, std::memory_order_relaxed);
          p->notifier.notify_one();
          p->notifier_stage.store(1, std::memory_order_release);

          two_thread_barrier(p->end_count, p->end_gen);
        }

        finished.fetch_add(1, std::memory_order_release);
      }
    });
  }

  while(ready.load(std::memory_order_acquire) != thread_count) {
    std::this_thread::yield();
  }

  std::vector<Clock::time_point> suspect_since(pair_count, Clock::time_point{});

  const auto test_deadline = Clock::now() + std::chrono::seconds(22);
  const auto suspect_grace = std::chrono::milliseconds(250);
  const auto round_grace = std::chrono::seconds(5);

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(Clock::now() >= test_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    std::fill(suspect_since.begin(), suspect_since.end(), Clock::time_point{});
    finished.store(0, std::memory_order_relaxed);
    current_round.store(round, std::memory_order_release);

    const auto round_start = Clock::now();

    while(finished.load(std::memory_order_acquire) != thread_count) {
      const auto now = Clock::now();

      for(int i = 0; i < pair_count; ++i) {
        PairState* p = pairs[i].get();

        const bool looks_lost =
          p->predicate.load(std::memory_order_relaxed) == 1 &&
          p->notifier_stage.load(std::memory_order_acquire) == 1 &&
          p->waiter_stage.load(std::memory_order_acquire) == 2 &&
          p->notifier.num_waiters() == 1;

        if(looks_lost) {
          if(suspect_since[i] == Clock::time_point{}) {
            suspect_since[i] = now;
          }
          else if(now - suspect_since[i] >= suspect_grace) {
            std::fprintf(
              stderr,
              "pair=%d attempt=%d waiter_stage=%d notifier_stage=%d waiters=%zu\n",
              i,
              p->attempt.load(std::memory_order_relaxed),
              p->waiter_stage.load(std::memory_order_relaxed),
              p->notifier_stage.load(std::memory_order_relaxed),
              p->notifier.num_waiters()
            );
            fail("lost wakeup: waiter remained asleep after notify_one");
          }
        }
        else {
          suspect_since[i] = Clock::time_point{};
        }
      }

      if(now - round_start >= round_grace) {
        for(int i = 0; i < pair_count; ++i) {
          PairState* p = pairs[i].get();
          if(
            p->predicate.load(std::memory_order_relaxed) == 1 &&
            p->notifier_stage.load(std::memory_order_acquire) == 1 &&
            p->waiter_stage.load(std::memory_order_acquire) == 2 &&
            p->notifier.num_waiters() == 1
          ) {
            fail("round stalled with a waiter still registered after notify_one");
          }
        }
        fail("round did not complete within bounded time");
      }

      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  current_round.store(-1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

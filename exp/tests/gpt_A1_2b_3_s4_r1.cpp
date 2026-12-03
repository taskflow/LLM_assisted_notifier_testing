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

using clock_type = std::chrono::steady_clock;

struct alignas(64) Pair {
  tf::AtomicNotifier notifier;
  alignas(64) std::atomic<bool> predicate;
  alignas(64) std::atomic<int> waiter_done;
  alignas(64) std::atomic<int> notifier_done;
  alignas(64) std::atomic<int> committing;

  Pair() :
    notifier(1),
    predicate(false),
    waiter_done(0),
    notifier_done(0),
    committing(0) {
  }
};

[[noreturn]] static void fail_at(
  const char* why,
  int round,
  int iter,
  int pair
) {
  static char buf[256];
  std::snprintf(
    buf,
    sizeof(buf),
    "%s at ROUND %d iteration %d pair %d",
    why,
    round,
    iter,
    pair
  );
  fail(buf);
}

int main() {
  using namespace std::chrono;

  constexpr int PAIRS = 8;
  constexpr int MAX_ROUNDS = 200;
  constexpr int ITERS_PER_ROUND = 1000;
  constexpr int TOTAL_ITERS = MAX_ROUNDS * ITERS_PER_ROUND;

  const auto global_deadline = clock_type::now() + seconds(23);

  std::vector<Pair*> pairs;
  pairs.reserve(PAIRS);
  for(int i = 0; i < PAIRS; ++i) {
    pairs.push_back(new Pair());
  }

  std::atomic<int> phase{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> threads;
  threads.reserve(PAIRS * 2);

  for(int p = 0; p < PAIRS; ++p) {
    Pair* pair = pairs[p];

    threads.emplace_back([&, pair] {
      for(int iter = 1; iter <= TOTAL_ITERS; ++iter) {
        while(!stop.load(std::memory_order_acquire) &&
              phase.load(std::memory_order_acquire) < iter) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        pair->notifier.prepare_wait(0);

        if(pair->predicate.load(std::memory_order_acquire)) {
          pair->notifier.cancel_wait(0);
        }
        else {
          pair->committing.store(iter, std::memory_order_release);
          pair->notifier.commit_wait(0);
        }

        pair->waiter_done.store(iter, std::memory_order_release);
      }
    });

    threads.emplace_back([&, pair] {
      for(int iter = 1; iter <= TOTAL_ITERS; ++iter) {
        while(!stop.load(std::memory_order_acquire) &&
              phase.load(std::memory_order_acquire) < iter) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        pair->predicate.store(true, std::memory_order_release);
        pair->notifier.notify_one();
        pair->notifier_done.store(iter, std::memory_order_release);
      }
    });
  }

  int iter = 0;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(clock_type::now() + seconds(4) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(int k = 0; k < ITERS_PER_ROUND; ++k) {
      ++iter;

      for(int p = 0; p < PAIRS; ++p) {
        pairs[p]->predicate.store(false, std::memory_order_release);
        pairs[p]->committing.store(0, std::memory_order_release);
      }

      phase.store(iter, std::memory_order_release);

      const auto notify_deadline = clock_type::now() + seconds(3);

      for(;;) {
        bool all_notifiers_done = true;

        for(int p = 0; p < PAIRS; ++p) {
          if(pairs[p]->notifier_done.load(std::memory_order_acquire) < iter) {
            all_notifiers_done = false;
            break;
          }
        }

        if(all_notifiers_done) {
          break;
        }

        if(clock_type::now() >= notify_deadline) {
          fail_at("notifier thread did not complete", round, iter, -1);
        }

        std::this_thread::yield();
      }

      const auto waiter_deadline = clock_type::now() + seconds(2);

      for(;;) {
        bool all_waiters_done = true;

        for(int p = 0; p < PAIRS; ++p) {
          if(pairs[p]->waiter_done.load(std::memory_order_acquire) < iter) {
            all_waiters_done = false;
            break;
          }
        }

        if(all_waiters_done) {
          break;
        }

        if(clock_type::now() >= waiter_deadline) {
          int stuck_pair = -1;

          for(int p = 0; p < PAIRS; ++p) {
            if(pairs[p]->waiter_done.load(std::memory_order_acquire) < iter &&
               pairs[p]->committing.load(std::memory_order_acquire) == iter &&
               pairs[p]->notifier_done.load(std::memory_order_acquire) >= iter &&
               pairs[p]->notifier.num_waiters() == 1) {
              stuck_pair = p;
              break;
            }
          }

          if(stuck_pair < 0) {
            fail_at("waiter did not complete, but was not observed in commit_wait", round, iter, -1);
          }

          const auto rescue_deadline = clock_type::now() + seconds(1);

          while(clock_type::now() < rescue_deadline) {
            for(int p = 0; p < PAIRS; ++p) {
              if(pairs[p]->waiter_done.load(std::memory_order_acquire) < iter) {
                pairs[p]->notifier.notify_all();
              }
            }

            bool all_rescued = true;
            for(int p = 0; p < PAIRS; ++p) {
              if(pairs[p]->waiter_done.load(std::memory_order_acquire) < iter) {
                all_rescued = false;
                break;
              }
            }

            if(all_rescued) {
              fail_at(
                "lost wake: commit_wait blocked after concurrent notify_one",
                round,
                iter,
                stuck_pair
              );
            }

            std::this_thread::sleep_for(milliseconds(1));
          }

          fail_at("commit_wait did not return even after rescue notifications", round, iter, stuck_pair);
        }

        std::this_thread::yield();
      }

      for(int p = 0; p < PAIRS; ++p) {
        if(pairs[p]->notifier.num_waiters() != 0) {
          fail_at("waiter count was not zero after completed iteration", round, iter, p);
        }
      }

      if(clock_type::now() + seconds(4) >= global_deadline) {
        round = MAX_ROUNDS + 1;
        break;
      }
    }
  }

  stop.store(true, std::memory_order_release);
  phase.store(TOTAL_ITERS + 1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  for(Pair* p : pairs) {
    delete p;
  }

  return 0;
}

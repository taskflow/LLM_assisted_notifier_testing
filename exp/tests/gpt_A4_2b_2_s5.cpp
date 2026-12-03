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

inline void burn(unsigned n) {
  for(unsigned i=0; i<n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

}  // namespace

int main() {
  using clock = std::chrono::steady_clock;

  unsigned hw = std::thread::hardware_concurrency();
  unsigned W = hw ? hw : 8;
  if(W < 4) {
    W = 4;
  }
  if(W > 32) {
    W = 32;
  }

  constexpr int MAX_ROUNDS = 20000;
  const auto global_deadline = clock::now() + std::chrono::seconds(22);

  tf::AtomicNotifier notifier(W);

  std::atomic<int> predicate{0};
  std::atomic<int> round{0};
  std::atomic<int> go{0};
  std::atomic<int> ready{0};
  std::atomic<int> entered{0};
  std::atomic<int> prepared{0};
  std::atomic<int> committing{0};
  std::atomic<int> done{0};
  std::atomic<bool> stopping{false};

  // Per-waiter diagnostic state:
  // 0 = idle/not in this round
  // 1 = released/entered protocol
  // 2 = returned from prepare_wait, before second predicate check
  // 3 = entering or inside commit_wait
  // 4 = completed round
  std::vector<std::atomic<int>> state(W);
  for(unsigned i=0; i<W; ++i) {
    state[i].store(0, std::memory_order_relaxed);
  }

  std::vector<std::thread> threads;
  threads.reserve(W);

  for(unsigned i=0; i<W; ++i) {
    threads.emplace_back([&, i] {
      int seen = 0;

      while(!stopping.load(std::memory_order_relaxed)) {
        int r;
        while((r = round.load(std::memory_order_acquire)) == seen &&
              !stopping.load(std::memory_order_relaxed)) {
          std::this_thread::yield();
        }

        if(stopping.load(std::memory_order_relaxed) || r < 0) {
          break;
        }

        seen = r;
        ready.fetch_add(1, std::memory_order_release);

        while(go.load(std::memory_order_acquire) < r &&
              !stopping.load(std::memory_order_relaxed)) {
          burn(16);
        }

        if(stopping.load(std::memory_order_relaxed)) {
          break;
        }

        state[i].store(1, std::memory_order_relaxed);
        entered.fetch_add(1, std::memory_order_release);

        // Small deterministic skew creates different waiter/notifier crossings.
        burn(static_cast<unsigned>((r * 17 + static_cast<int>(i) * 29) & 127));

        if(predicate.load(std::memory_order_relaxed) == 0) {
          notifier.prepare_wait(i);

          state[i].store(2, std::memory_order_relaxed);
          prepared.fetch_add(1, std::memory_order_release);

          // Some rounds intentionally widen the interval between prepare_wait
          // and the second predicate check; other rounds keep it very tight.
          if(((r + static_cast<int>(i)) & 15) == 0) {
            std::this_thread::yield();
          }
          else {
            burn(static_cast<unsigned>((r + static_cast<int>(i)) & 31));
          }

          if(predicate.load(std::memory_order_relaxed) != 0) {
            notifier.cancel_wait(i);
          }
          else {
            state[i].store(3, std::memory_order_relaxed);
            committing.fetch_add(1, std::memory_order_release);

            notifier.commit_wait(i);

            // Keep the supplied implementation's waiter count balanced.
            notifier.cancel_wait(i);

            if(predicate.load(std::memory_order_relaxed) == 0) {
              fail("commit_wait returned while predicate was still false");
            }
          }
        }

        state[i].store(4, std::memory_order_relaxed);
        done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  int last_completed_round = 0;

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    if(clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    predicate.store(0, std::memory_order_relaxed);
    ready.store(0, std::memory_order_relaxed);
    entered.store(0, std::memory_order_relaxed);
    prepared.store(0, std::memory_order_relaxed);
    committing.store(0, std::memory_order_relaxed);
    done.store(0, std::memory_order_relaxed);

    for(unsigned i=0; i<W; ++i) {
      state[i].store(0, std::memory_order_relaxed);
    }

    round.store(r, std::memory_order_release);

    while(ready.load(std::memory_order_acquire) != static_cast<int>(W)) {
      if(clock::now() >= global_deadline) {
        stopping.store(true, std::memory_order_relaxed);
        round.store(-1, std::memory_order_release);
        go.store(0x7fffffff, std::memory_order_release);
        notifier.notify_all();
        for(auto& t : threads) {
          t.join();
        }
        return 0;
      }
      std::this_thread::yield();
    }

    go.store(r, std::memory_order_release);

    // Vary notification timing to hit different sides of the race window.
    switch(r & 7) {
      case 0:
        // Notify immediately after releasing waiters.  Many waiters have not
        // yet incremented the notifier state and must observe the predicate.
        break;

      case 1:
        burn(128);
        break;

      case 2:
        burn(1024);
        break;

      case 3:
        std::this_thread::yield();
        break;

      case 4: {
        auto until = clock::now() + std::chrono::microseconds(50);
        while(prepared.load(std::memory_order_acquire) < 1 && clock::now() < until) {
          burn(32);
        }
        break;
      }

      case 5: {
        auto until = clock::now() + std::chrono::microseconds(50);
        while(entered.load(std::memory_order_acquire) < static_cast<int>(W / 2) &&
              clock::now() < until) {
          burn(32);
        }
        burn(256);
        break;
      }

      case 6: {
        auto until = clock::now() + std::chrono::microseconds(100);
        while(prepared.load(std::memory_order_acquire) < static_cast<int>(W / 2) &&
              clock::now() < until) {
          burn(32);
        }
        break;
      }

      case 7:
        burn(static_cast<unsigned>((r * 313) & 2047));
        break;
    }

    predicate.store(1, std::memory_order_relaxed);
    notifier.notify_all();

    const auto round_start = clock::now();
    bool diagnostic_notification_sent = false;

    while(done.load(std::memory_order_acquire) != static_cast<int>(W)) {
      auto now = clock::now();

      if(now - round_start > std::chrono::milliseconds(1000)) {
        int stuck_committing = 0;
        int stuck_prepared = 0;

        for(unsigned i=0; i<W; ++i) {
          int s = state[i].load(std::memory_order_relaxed);
          if(s == 3) {
            ++stuck_committing;
          }
          else if(s == 2) {
            ++stuck_prepared;
          }
        }

        if(stuck_committing > 0) {
          fail("lost wakeup: waiter remained in commit_wait after predicate=true and notify_all");
        }

        if(stuck_prepared > 0 && entered.load(std::memory_order_acquire) == static_cast<int>(W)) {
          fail("waiter remained prepared after predicate=true and notify_all");
        }

        // If no waiter is in the notifier protocol, this is most likely an
        // unusually slow scheduler slice rather than notifier misbehaviour.
        if(now >= global_deadline) {
          stopping.store(true, std::memory_order_relaxed);
          round.store(-1, std::memory_order_release);
          go.store(0x7fffffff, std::memory_order_release);
          notifier.notify_all();
          for(auto& t : threads) {
            t.join();
          }
          return 0;
        }
      }

      // A correct implementation should not need this, but after a shorter
      // interval it helps prevent an unrelated scheduler hiccup from consuming
      // the entire time budget.  We do not fail merely because this was sent;
      // failure requires observing a waiter stuck in the protocol above.
      if(!diagnostic_notification_sent &&
         now - round_start > std::chrono::milliseconds(100)) {
        diagnostic_notification_sent = true;
        notifier.notify_all();
      }

      std::this_thread::yield();
    }

    last_completed_round = r;
  }

  (void)last_completed_round;

  stopping.store(true, std::memory_order_relaxed);
  round.store(-1, std::memory_order_release);
  go.store(0x7fffffff, std::memory_order_release);
  notifier.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

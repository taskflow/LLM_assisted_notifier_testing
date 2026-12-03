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

inline void small_gap(size_t id, int round) {
  // Vary the distance between the first false predicate check and prepare_wait.
  // Most iterations keep the window tiny; some give the notifier thread just
  // enough time to run before the waiter publishes its pre-wait state.
  unsigned x = static_cast<unsigned>(round * 2654435761u) ^
               static_cast<unsigned>((id + 1u) * 2246822519u);

  switch((x >> 27) & 7u) {
    case 0:
      return;
    case 1:
      for(unsigned i = 0; i < (x & 31u); ++i) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
      return;
    case 2:
      for(unsigned i = 0; i < (x & 127u); ++i) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
      return;
    case 3:
      std::this_thread::yield();
      return;
    default:
      for(unsigned i = 0; i < (x & 7u); ++i) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
      return;
  }
}

}  // namespace

int main() {
  unsigned hc = std::thread::hardware_concurrency();

  // Use independent one-waiter notifiers.  This avoids notify_all masking the
  // race by waking other already-committed waiters, and it lets each notifier
  // fire immediately after its paired waiter has observed predicate == false.
  size_t N = hc ? static_cast<size_t>(hc) / 2u : 4u;
  if(N < 4u) {
    N = 4u;
  }
  if(N > 16u) {
    N = 16u;
  }

  std::vector<tf::NonblockingNotifier*> notifiers;
  notifiers.reserve(N);
  for(size_t i = 0; i < N; ++i) {
    notifiers.push_back(new tf::NonblockingNotifier(1));
  }

  std::vector<std::atomic<int>> predicate(N);
  std::vector<std::atomic<int>> ready_round(N);
  std::vector<std::atomic<int>> notified_round(N);
  std::vector<std::atomic<int>> done_round(N);

  for(size_t i = 0; i < N; ++i) {
    predicate[i].store(0, std::memory_order_relaxed);
    ready_round[i].store(0, std::memory_order_relaxed);
    notified_round[i].store(0, std::memory_order_relaxed);
    done_round[i].store(0, std::memory_order_relaxed);
  }

  std::atomic<int> current_round {0};
  std::atomic<int> stop {0};

  std::vector<std::thread> waiters;
  std::vector<std::thread> signalers;
  waiters.reserve(N);
  signalers.reserve(N);

  for(size_t id = 0; id < N; ++id) {
    waiters.emplace_back([&, id] {
      for(int r = 1; ; ++r) {
        while(current_round.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // This is the first check in the documented two-phase wait pattern.
        if(predicate[id].load(std::memory_order_relaxed) != 0) {
          fail("predicate was already true at initial wait check");
        }

        // Tell the paired notifier to perform predicate=true; notify_one()
        // immediately.  The waiter then continues toward prepare_wait, creating
        // the vulnerable update-then-check race window.
        ready_round[id].store(r, std::memory_order_release);

        small_gap(id, r);

        notifiers[id]->prepare_wait(0);

        // Deliberately relaxed: the notifier protocol is supposed to provide
        // the lost-wakeup ordering between this load and notify_one().
        if(predicate[id].load(std::memory_order_relaxed) != 0) {
          notifiers[id]->cancel_wait(0);
        }
        else {
          notifiers[id]->commit_wait(0);
        }

        done_round[id].store(r, std::memory_order_release);
      }
    });

    signalers.emplace_back([&, id] {
      for(int r = 1; ; ++r) {
        while(ready_round[id].load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::atomic_signal_fence(std::memory_order_seq_cst);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // Predicate update followed by notification, as required by the
        // notifier contract.  The store is relaxed on purpose.
        predicate[id].store(1, std::memory_order_relaxed);
        notifiers[id]->notify_one();

        notified_round[id].store(r, std::memory_order_release);
      }
    });
  }

  const auto test_start = std::chrono::steady_clock::now();
  const auto start_new_round_limit = test_start + std::chrono::seconds(20);
  constexpr int max_rounds = 1000000;

  for(int r = 1; r <= max_rounds; ++r) {
    if(std::chrono::steady_clock::now() >= start_new_round_limit) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    for(size_t i = 0; i < N; ++i) {
      predicate[i].store(0, std::memory_order_relaxed);
    }

    current_round.store(r, std::memory_order_release);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    std::chrono::steady_clock::time_point stuck_since {};
    bool saw_stuck_waiter = false;

    for(;;) {
      size_t done = 0;
      size_t notified = 0;
      size_t committed_waiters = 0;

      for(size_t i = 0; i < N; ++i) {
        if(done_round[i].load(std::memory_order_acquire) >= r) {
          ++done;
        }
        if(notified_round[i].load(std::memory_order_acquire) >= r) {
          ++notified;
        }
        committed_waiters += notifiers[i]->num_waiters();
      }

      if(done == N && notified == N) {
        break;
      }

      auto now = std::chrono::steady_clock::now();

      // Once all signalers have completed predicate=true; notify_one(), a
      // committed waiter that remains parked indicates a missed wakeup.
      if(notified == N && committed_waiters != 0) {
        if(!saw_stuck_waiter) {
          saw_stuck_waiter = true;
          stuck_since = now;
        }
        else if(now - stuck_since > std::chrono::milliseconds(100)) {
          fail("lost wakeup: notified predicate is true but a waiter remained asleep");
        }
      }
      else {
        saw_stuck_waiter = false;
      }

      if(now > deadline) {
        if(notified == N && committed_waiters != 0) {
          fail("lost wakeup: round timed out with committed waiters still present");
        }
        fail("round timed out before all waiters completed");
      }

      std::this_thread::yield();
    }
  }

  stop.store(1, std::memory_order_release);
  current_round.store(1000000000, std::memory_order_release);

  for(auto& t : waiters) {
    t.join();
  }
  for(auto& t : signalers) {
    t.join();
  }

  for(auto* n : notifiers) {
    delete n;
  }

  return 0;
}

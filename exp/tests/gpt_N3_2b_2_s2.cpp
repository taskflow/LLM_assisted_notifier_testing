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

using Clock = std::chrono::steady_clock;

static inline void small_pause(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

static bool all_at_least(const std::vector<std::atomic<int>>& v, int r) {
  for(const auto& x : v) {
    if(x.load(std::memory_order_acquire) < r) {
      return false;
    }
  }
  return true;
}

static bool wait_all_until(
  const std::vector<std::atomic<int>>& v,
  int r,
  Clock::time_point deadline
) {
  while(Clock::now() < deadline) {
    if(all_at_least(v, r)) {
      return true;
    }
    std::this_thread::yield();
  }
  return all_at_least(v, r);
}

}  // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) {
    hw = 4;
  }

  // Independent one-waiter pairs avoid "wrong waiter" false positives while
  // still creating heavy scheduling pressure.
  int pairs = static_cast<int>(hw * 2);
  if(pairs < 4) {
    pairs = 4;
  }
  if(pairs > 32) {
    pairs = 32;
  }

  constexpr int MAX_ROUNDS = 20000;
  const auto overall_deadline = Clock::now() + std::chrono::seconds(22);

  std::vector<tf::NonblockingNotifier*> raw_notifiers;
  raw_notifiers.reserve(static_cast<size_t>(pairs));
  for(int i = 0; i < pairs; ++i) {
    raw_notifiers.push_back(new tf::NonblockingNotifier(1));
  }

  std::vector<std::atomic<int>> waiter_ready(static_cast<size_t>(pairs));
  std::vector<std::atomic<int>> signaler_ready(static_cast<size_t>(pairs));
  std::vector<std::atomic<int>> about_to_wait(static_cast<size_t>(pairs));
  std::vector<std::atomic<int>> signaled(static_cast<size_t>(pairs));
  std::vector<std::atomic<int>> done(static_cast<size_t>(pairs));
  std::vector<std::atomic<int>> epoch(static_cast<size_t>(pairs));

  for(int i = 0; i < pairs; ++i) {
    waiter_ready[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
    signaler_ready[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
    about_to_wait[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
    signaled[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
    done[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
    epoch[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
  }

  std::atomic<int> release_round {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> waiters;
  std::vector<std::thread> signalers;
  waiters.reserve(static_cast<size_t>(pairs));
  signalers.reserve(static_cast<size_t>(pairs));

  for(int p = 0; p < pairs; ++p) {

    waiters.emplace_back([&, p] {
      auto& n = *raw_notifiers[static_cast<size_t>(p)];
      const size_t idx = static_cast<size_t>(p);

      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        waiter_ready[idx].store(r, std::memory_order_release);

        while(release_round.load(std::memory_order_acquire) < r &&
              !stop.load(std::memory_order_relaxed)) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        for(;;) {
          if(epoch[idx].load(std::memory_order_relaxed) >= r) {
            break;
          }

          n.prepare_wait(0);

          // This marker is intentionally relaxed: it is only a timing aid to
          // place notify_one close to prepare/commit, not a synchronization
          // edge that should make the notifier algorithm easier.
          about_to_wait[idx].store(r, std::memory_order_relaxed);

          unsigned h = static_cast<unsigned>((r * 1103515245u) ^
                                             (p * 2654435761u));
          if((h & 7u) == 0u) {
            std::this_thread::yield();
          }
          else {
            small_pause(h & 31u);
          }

          if(epoch[idx].load(std::memory_order_relaxed) >= r) {
            n.cancel_wait(0);
            break;
          }

          n.commit_wait(0);
        }

        done[idx].store(r, std::memory_order_release);
      }
    });

    signalers.emplace_back([&, p] {
      auto& n = *raw_notifiers[static_cast<size_t>(p)];
      const size_t idx = static_cast<size_t>(p);

      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        signaler_ready[idx].store(r, std::memory_order_release);

        while(release_round.load(std::memory_order_acquire) < r &&
              !stop.load(std::memory_order_relaxed)) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        // Prefer to notify after the waiter has executed prepare_wait, but
        // keep this bounded so the test cannot hang if scheduling is odd.
        for(int spins = 0;
            spins < 100000 &&
            about_to_wait[idx].load(std::memory_order_relaxed) < r;
            ++spins) {
          if((spins & 63) == 0) {
            std::this_thread::yield();
          }
          else {
            small_pause(1);
          }
        }

        unsigned h = static_cast<unsigned>((p + 1) * 2246822519u) ^
                     static_cast<unsigned>(r * 3266489917u);

        // Timing mix: immediate notify stresses the pre-wait path; delayed
        // notify lets the waiter more often reach commit_wait/_park.
        if((h & 3u) == 0u) {
          std::this_thread::yield();
        }
        else {
          small_pause(h & 63u);
        }

        epoch[idx].store(r, std::memory_order_relaxed);
        n.notify_one();
        signaled[idx].store(r, std::memory_order_release);
      }
    });
  }

  int completed_rounds = 0;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(Clock::now() >= overall_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    auto ready_deadline = Clock::now() + std::chrono::seconds(2);
    if(!wait_all_until(waiter_ready, r, ready_deadline)) {
      fail("waiter threads failed to reach the round barrier");
    }
    if(!wait_all_until(signaler_ready, r, ready_deadline)) {
      fail("notifier threads failed to reach the round barrier");
    }

    release_round.store(r, std::memory_order_release);

    auto signal_deadline = Clock::now() + std::chrono::seconds(2);
    if(!wait_all_until(signaled, r, signal_deadline)) {
      fail("notify_one did not return in a bounded time");
    }

    auto round_deadline = Clock::now() + std::chrono::milliseconds(500);
    bool round_done = false;

    while(Clock::now() < round_deadline) {
      if(all_at_least(done, r)) {
        round_done = true;
        break;
      }

      for(int p = 0; p < pairs; ++p) {
        const size_t idx = static_cast<size_t>(p);

        if(done[idx].load(std::memory_order_acquire) >= r) {
          continue;
        }
        if(signaled[idx].load(std::memory_order_acquire) < r) {
          continue;
        }
        if(epoch[idx].load(std::memory_order_relaxed) < r) {
          continue;
        }

        if(raw_notifiers[idx]->num_waiters() > 0) {
          auto confirm_until = Clock::now() + std::chrono::milliseconds(10);
          bool still_parked = true;

          while(Clock::now() < confirm_until) {
            if(done[idx].load(std::memory_order_acquire) >= r ||
               raw_notifiers[idx]->num_waiters() == 0) {
              still_parked = false;
              break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }

          if(still_parked &&
             done[idx].load(std::memory_order_acquire) < r &&
             raw_notifiers[idx]->num_waiters() > 0) {
            fail("waiter remained parked after predicate store and notify_one returned");
          }
        }
      }

      std::this_thread::yield();
    }

    if(!round_done) {
      if(all_at_least(done, r)) {
        round_done = true;
      }
      else {
        // Avoid mistaking a very slow scheduler for a notifier bug.  A real
        // lost wakeup normally has already been caught above as a parked waiter
        // after notify_one returned.
        for(int p = 0; p < pairs; ++p) {
          raw_notifiers[static_cast<size_t>(p)]->notify_all();
        }

        auto rescue_deadline = Clock::now() + std::chrono::milliseconds(300);
        if(!wait_all_until(done, r, rescue_deadline)) {
          fail("round did not complete after bounded rescue notifications");
        }
      }
    }

    completed_rounds = r;
  }

  stop.store(true, std::memory_order_relaxed);
  release_round.store(MAX_ROUNDS + 1, std::memory_order_release);

  for(auto& t : signalers) {
    t.join();
  }
  for(auto& t : waiters) {
    t.join();
  }

  for(auto* n : raw_notifiers) {
    delete n;
  }

  std::fprintf(stderr, "completed %d rounds with %d notifier pairs\n",
               completed_rounds, pairs);
  return 0;
}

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

  int pairs = static_cast<int>(hw * 2);
  if(pairs < 4) {
    pairs = 4;
  }
  if(pairs > 32) {
    pairs = 32;
  }

  constexpr int MAX_ROUNDS = 20000;
  const auto overall_deadline = Clock::now() + std::chrono::seconds(23);

  std::vector<tf::NonblockingNotifier*> notifiers;
  notifiers.reserve(static_cast<std::size_t>(pairs));
  for(int i = 0; i < pairs; ++i) {
    notifiers.push_back(new tf::NonblockingNotifier(1));
  }

  std::vector<std::atomic<int>> predicate(static_cast<std::size_t>(pairs));
  std::vector<std::atomic<int>> waiter_ready(static_cast<std::size_t>(pairs));
  std::vector<std::atomic<int>> signaler_ready(static_cast<std::size_t>(pairs));
  std::vector<std::atomic<int>> checked_false(static_cast<std::size_t>(pairs));
  std::vector<std::atomic<int>> signaled(static_cast<std::size_t>(pairs));
  std::vector<std::atomic<int>> done(static_cast<std::size_t>(pairs));

  for(int i = 0; i < pairs; ++i) {
    const auto idx = static_cast<std::size_t>(i);
    predicate[idx].store(0, std::memory_order_relaxed);
    waiter_ready[idx].store(0, std::memory_order_relaxed);
    signaler_ready[idx].store(0, std::memory_order_relaxed);
    checked_false[idx].store(0, std::memory_order_relaxed);
    signaled[idx].store(0, std::memory_order_relaxed);
    done[idx].store(0, std::memory_order_relaxed);
  }

  std::atomic<int> release_round {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> waiters;
  std::vector<std::thread> signalers;
  waiters.reserve(static_cast<std::size_t>(pairs));
  signalers.reserve(static_cast<std::size_t>(pairs));

  for(int p = 0; p < pairs; ++p) {

    waiters.emplace_back([&, p] {
      auto& n = *notifiers[static_cast<std::size_t>(p)];
      const auto idx = static_cast<std::size_t>(p);

      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        waiter_ready[idx].store(r, std::memory_order_release);

        while(release_round.load(std::memory_order_acquire) < r &&
              !stop.load(std::memory_order_relaxed)) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        if(predicate[idx].load(std::memory_order_acquire) >= r) {
          done[idx].store(r, std::memory_order_release);
          continue;
        }

        n.prepare_wait(0);

        // This is the important part the previous test did not force:
        // the waiter has completed prepare_wait and has re-checked the
        // predicate while it is still false.  A correct notifier must handle
        // a notify_one that happens after this point but before commit_wait.
        if(predicate[idx].load(std::memory_order_acquire) >= r) {
          n.cancel_wait(0);
          done[idx].store(r, std::memory_order_release);
          continue;
        }

        checked_false[idx].store(r, std::memory_order_release);

        // Wait until notify_one has actually returned.  This deliberately
        // makes commit_wait consume the pre-wait notification credit rather
        // than relying on a later unpark.
        while(signaled[idx].load(std::memory_order_acquire) < r &&
              !stop.load(std::memory_order_relaxed)) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_relaxed)) {
          n.cancel_wait(0);
          break;
        }

        unsigned h = static_cast<unsigned>((r * 1103515245u) ^
                                           (p * 2654435761u));
        if((h & 3u) == 0u) {
          std::this_thread::yield();
        }
        else {
          small_pause(h & 31u);
        }

        n.commit_wait(0);

        if(predicate[idx].load(std::memory_order_acquire) < r) {
          fail("commit_wait returned before the notified predicate became visible");
        }

        done[idx].store(r, std::memory_order_release);
      }
    });

    signalers.emplace_back([&, p] {
      auto& n = *notifiers[static_cast<std::size_t>(p)];
      const auto idx = static_cast<std::size_t>(p);

      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        signaler_ready[idx].store(r, std::memory_order_release);

        while(release_round.load(std::memory_order_acquire) < r &&
              !stop.load(std::memory_order_relaxed)) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        while(checked_false[idx].load(std::memory_order_acquire) < r &&
              !stop.load(std::memory_order_relaxed)) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        predicate[idx].store(r, std::memory_order_release);

        unsigned h = static_cast<unsigned>((p + 1) * 2246822519u) ^
                     static_cast<unsigned>(r * 3266489917u);
        if((h & 7u) == 0u) {
          std::this_thread::yield();
        }
        else {
          small_pause(h & 15u);
        }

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

    const auto ready_deadline = Clock::now() + std::chrono::seconds(2);
    if(!wait_all_until(waiter_ready, r, ready_deadline)) {
      fail("waiter threads failed to reach the round barrier");
    }
    if(!wait_all_until(signaler_ready, r, ready_deadline)) {
      fail("signaler threads failed to reach the round barrier");
    }

    release_round.store(r, std::memory_order_release);

    const auto signal_deadline = Clock::now() + std::chrono::seconds(2);
    if(!wait_all_until(checked_false, r, signal_deadline)) {
      fail("waiters failed to reach the post-recheck pre-commit window");
    }
    if(!wait_all_until(signaled, r, signal_deadline)) {
      fail("notify_one did not return in a bounded time");
    }

    bool round_done = false;
    const auto done_deadline = Clock::now() + std::chrono::milliseconds(750);

    while(Clock::now() < done_deadline) {
      if(all_at_least(done, r)) {
        round_done = true;
        break;
      }

      for(int p = 0; p < pairs; ++p) {
        const auto idx = static_cast<std::size_t>(p);

        if(done[idx].load(std::memory_order_acquire) >= r) {
          continue;
        }
        if(signaled[idx].load(std::memory_order_acquire) < r) {
          continue;
        }

        if(notifiers[idx]->num_waiters() > 0) {
          const auto confirm_until = Clock::now() + std::chrono::milliseconds(10);
          bool still_parked = true;

          while(Clock::now() < confirm_until) {
            if(done[idx].load(std::memory_order_acquire) >= r ||
               notifiers[idx]->num_waiters() == 0) {
              still_parked = false;
              break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
          }

          if(still_parked &&
             done[idx].load(std::memory_order_acquire) < r &&
             notifiers[idx]->num_waiters() > 0) {
            fail("waiter parked even though notify_one returned before commit_wait");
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
        // Avoid treating a very slow scheduler as a notifier failure.  If the
        // waiter truly parked, the num_waiters check above normally catches it.
        for(auto* n : notifiers) {
          n->notify_all();
        }

        const auto rescue_deadline = Clock::now() + std::chrono::milliseconds(300);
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

  for(auto* n : notifiers) {
    delete n;
  }

  std::fprintf(stderr, "completed %d rounds with %d notifier pairs\n",
               completed_rounds, pairs);

  return 0;
}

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

// The previous test waited until num_waiters() == NUM_WAITERS before notifying.
// In this implementation num_waiters() observes Waiter::kWaiting, which means
// the waiter has already passed the dangerous publication/park transition.
// That turns the test into a test of already-parked waiters and largely avoids
// the race we want to exercise.
//
// This test deliberately notifies after waiters have prepared and rechecked the
// predicate as false, but before they are allowed to call commit_wait(), and in
// other rounds releases them into commit_wait() concurrently with notify calls.
// This simulates preemption between the predicate recheck and commit_wait and
// increases the chance of hitting the commit/publication/park races.

constexpr int NUM_WAITERS = 64;
constexpr int MAX_ROUNDS  = 10000;
constexpr int NOTIFIER_THREADS = 4;

void small_jitter(unsigned x) {
  const unsigned spins = x & 0x3f;
  for(unsigned i=0; i<spins; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
  if(x & 0x40) {
    std::this_thread::yield();
  }
}

template <typename P>
void wait_until_or_fail(P&& pred, Clock::time_point deadline, const char* why) {
  unsigned spins = 0;
  while(!pred()) {
    if(Clock::now() >= deadline) {
      fail(why);
    }
    if((++spins & 0x3f) == 0) {
      std::this_thread::yield();
    }
  }
}

void wait_woke_exact(
  std::atomic<int>& woke,
  int expected,
  Clock::time_point deadline,
  const char* why
) {
  unsigned spins = 0;
  while(true) {
    const int w = woke.load(std::memory_order_acquire);
    if(w == expected) {
      return;
    }
    if(w > expected) {
      fail("too many waiters woke");
    }
    if(Clock::now() >= deadline) {
      fail(why);
    }
    if((++spins & 0x3f) == 0) {
      std::this_thread::yield();
    }
  }
}

void require_no_extra_wakes_for(
  std::atomic<int>& woke,
  int expected,
  std::chrono::microseconds duration
) {
  const auto end = Clock::now() + duration;
  while(Clock::now() < end) {
    if(woke.load(std::memory_order_acquire) != expected) {
      fail("wrong number of waiters woke");
    }
    std::this_thread::yield();
  }
}

}  // namespace

int main() {

  tf::NonblockingNotifier notifier(NUM_WAITERS);

  std::atomic<int> start_gen {0};
  std::atomic<bool> stop {false};

  std::atomic<int> precommit {0};
  std::atomic<int> woke {0};
  std::atomic<int> done {0};
  std::atomic<int> tokens {0};
  std::atomic<bool> commit_go {false};

  std::vector<std::thread> waiters;
  waiters.reserve(NUM_WAITERS);

  for(int i=0; i<NUM_WAITERS; ++i) {
    waiters.emplace_back([&, i] {
      int seen = 0;

      while(true) {
        int g = start_gen.load(std::memory_order_acquire);
        while(g == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
          g = start_gen.load(std::memory_order_acquire);
        }

        seen = g;

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // Normal two-phase protocol.  The controlling thread keeps tokens==0
        // until every waiter has prepared and rechecked the predicate as false.
        if(tokens.load(std::memory_order_acquire) > 0) {
          woke.fetch_add(1, std::memory_order_acq_rel);
          done.fetch_add(1, std::memory_order_release);
          continue;
        }

        notifier.prepare_wait(static_cast<size_t>(i));

        if(tokens.load(std::memory_order_acquire) > 0) {
          notifier.cancel_wait(static_cast<size_t>(i));
          woke.fetch_add(1, std::memory_order_acq_rel);
          done.fetch_add(1, std::memory_order_release);
          continue;
        }

        precommit.fetch_add(1, std::memory_order_release);

        while(!commit_go.load(std::memory_order_acquire)) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        notifier.commit_wait(static_cast<size_t>(i));

        woke.fetch_add(1, std::memory_order_acq_rel);
        done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto global_deadline = Clock::now() + std::chrono::seconds(23);

  for(int round=0; round<MAX_ROUNDS; ++round) {

    if(Clock::now() + std::chrono::seconds(2) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    precommit.store(0, std::memory_order_release);
    woke.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);
    tokens.store(0, std::memory_order_release);
    commit_go.store(false, std::memory_order_release);

    start_gen.fetch_add(1, std::memory_order_acq_rel);

    wait_until_or_fail(
      [&] {
        return precommit.load(std::memory_order_acquire) == NUM_WAITERS;
      },
      Clock::now() + std::chrono::seconds(2),
      "not all waiters reached the pre-commit window"
    );

    const int mode = round % 6;

    if(mode == 0) {
      // All waiters are prewaiters that have already rechecked the predicate as
      // false.  notify_all must cover them even though none is parked yet.
      tokens.store(NUM_WAITERS, std::memory_order_release);
      notifier.notify_all();
      commit_go.store(true, std::memory_order_release);

      wait_woke_exact(
        woke,
        NUM_WAITERS,
        Clock::now() + std::chrono::seconds(2),
        "notify_all lost prewaiter wakeups"
      );
    }
    else if(mode == 1) {
      // Same as above, but consume the prewaiters one at a time.
      tokens.store(NUM_WAITERS, std::memory_order_release);
      for(int i=0; i<NUM_WAITERS; ++i) {
        notifier.notify_one();
        if((i & 7) == 0) {
          std::this_thread::yield();
        }
      }
      commit_go.store(true, std::memory_order_release);

      wait_woke_exact(
        woke,
        NUM_WAITERS,
        Clock::now() + std::chrono::seconds(2),
        "notify_one lost prewaiter wakeups"
      );
    }
    else if(mode == 2) {
      // A single notify_one while all waiters are prewaiters should release
      // exactly one waiter.  The rest are then cleaned up with notify_all.
      tokens.store(1, std::memory_order_release);
      notifier.notify_one();
      commit_go.store(true, std::memory_order_release);

      wait_woke_exact(
        woke,
        1,
        Clock::now() + std::chrono::seconds(2),
        "single notify_one lost a prewaiter wakeup"
      );

      require_no_extra_wakes_for(
        woke,
        1,
        std::chrono::microseconds(200)
      );

      tokens.store(NUM_WAITERS, std::memory_order_release);
      notifier.notify_all();

      wait_woke_exact(
        woke,
        NUM_WAITERS,
        Clock::now() + std::chrono::seconds(2),
        "cleanup notify_all lost wakeups"
      );
    }
    else if(mode == 3) {
      // Release waiters into commit_wait and race several notifier threads
      // against the transition from prewaiter to committed/parked waiter.
      std::atomic<bool> notify_go {false};
      std::atomic<int> issued {0};
      std::vector<std::thread> notifiers;
      notifiers.reserve(NOTIFIER_THREADS);

      for(int t=0; t<NOTIFIER_THREADS; ++t) {
        notifiers.emplace_back([&, t] {
          while(!notify_go.load(std::memory_order_acquire)) {
            std::this_thread::yield();
          }

          while(true) {
            const int n = issued.fetch_add(1, std::memory_order_acq_rel);
            if(n >= NUM_WAITERS) {
              break;
            }
            small_jitter(static_cast<unsigned>(round * 131 + n * 17 + t));
            notifier.notify_one();
            if((n & 3) == 0) {
              std::this_thread::yield();
            }
          }
        });
      }

      tokens.store(NUM_WAITERS, std::memory_order_release);
      commit_go.store(true, std::memory_order_release);
      notify_go.store(true, std::memory_order_release);

      for(auto& t : notifiers) {
        t.join();
      }

      wait_woke_exact(
        woke,
        NUM_WAITERS,
        Clock::now() + std::chrono::seconds(2),
        "racing notify_one calls lost wakeups"
      );
    }
    else if(mode == 4) {
      // Race a notify_all with the commit path.  Depending on timing, the call
      // may see all prewaiters, all committed waiters, or a mixture.
      std::atomic<bool> notify_go {false};

      std::thread nt([&] {
        while(!notify_go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        small_jitter(static_cast<unsigned>(round * 97));
        notifier.notify_all();
      });

      tokens.store(NUM_WAITERS, std::memory_order_release);
      commit_go.store(true, std::memory_order_release);
      notify_go.store(true, std::memory_order_release);

      nt.join();

      wait_woke_exact(
        woke,
        NUM_WAITERS,
        Clock::now() + std::chrono::seconds(2),
        "racing notify_all lost wakeups"
      );
    }
    else {
      // Sequential notify_one calls, but only after releasing waiters into the
      // commit path.  The varying delay sweeps different interleavings.
      tokens.store(NUM_WAITERS, std::memory_order_release);
      commit_go.store(true, std::memory_order_release);

      small_jitter(static_cast<unsigned>(round * 193));

      for(int i=0; i<NUM_WAITERS; ++i) {
        small_jitter(static_cast<unsigned>(round + i * 29));
        notifier.notify_one();
        if((i & 1) == 0) {
          std::this_thread::yield();
        }
      }

      wait_woke_exact(
        woke,
        NUM_WAITERS,
        Clock::now() + std::chrono::seconds(2),
        "delayed notify_one sequence lost wakeups"
      );
    }

    wait_until_or_fail(
      [&] {
        return done.load(std::memory_order_acquire) == NUM_WAITERS;
      },
      Clock::now() + std::chrono::seconds(2),
      "not all waiters completed the round"
    );

    if(woke.load(std::memory_order_acquire) != NUM_WAITERS) {
      fail("final wake count for round was not exactly the waiter count");
    }
  }

  stop.store(true, std::memory_order_release);
  start_gen.fetch_add(1, std::memory_order_acq_rel);

  for(auto& t : waiters) {
    t.join();
  }

  return 0;
}

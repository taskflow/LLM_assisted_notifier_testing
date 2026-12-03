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

static inline void spin_pause(unsigned& spins) {
  if(++spins < 1000) {
    std::this_thread::yield();
  }
  else {
    std::this_thread::sleep_for(std::chrono::microseconds(20));
  }
}

static bool wait_value_at_least(
  const std::atomic<int>& value,
  int target,
  std::chrono::steady_clock::time_point deadline
) {
  unsigned spins = 0;

  while(std::chrono::steady_clock::now() < deadline) {
    if(value.load(std::memory_order_acquire) >= target) {
      return true;
    }
    spin_pause(spins);
  }

  return value.load(std::memory_order_acquire) >= target;
}

// This intentionally peeks at the first data member of NonblockingNotifier,
// which is the internal state word in the implementation under test.  The test
// does not modify it; it only uses the observation to time notify_all as close
// as possible to the commit_wait -> _park transition.
static uint64_t peek_notifier_state(tf::NonblockingNotifier& notifier) {
  auto* state = reinterpret_cast<std::atomic<uint64_t>*>(&notifier);
  return state->load(std::memory_order_acquire);
}

int main() {
  const unsigned hc0 = std::thread::hardware_concurrency();
  const unsigned hc = hc0 == 0 ? 4 : hc0;

  // Enough waiters to create frequent commit/park overlap, but capped so the
  // test remains bounded on small CI machines.
  const int N = static_cast<int>(
    hc * 8 < 64 ? 64 : (hc * 8 > 256 ? 256 : hc * 8)
  );

  const int RACERS = static_cast<int>(hc < 2 ? 2 : (hc > 4 ? 4 : hc));
  constexpr int MAX_ROUNDS = 20000;

  tf::NonblockingNotifier notifier(static_cast<size_t>(N));

  std::atomic<int> start_round {0};
  std::atomic<int> go_round {0};
  std::atomic<int> armed_round {0};
  std::atomic<int> notified_round {0};
  std::atomic<int> prepared {0};
  std::atomic<int> completed {0};
  std::atomic<int> stop {0};

  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(N));

  for(int id = 0; id < N; ++id) {
    workers.emplace_back([&, id] {
      for(int round = 1; round <= MAX_ROUNDS; ++round) {
        unsigned spins = 0;

        while(start_round.load(std::memory_order_acquire) < round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          spin_pause(spins);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        notifier.prepare_wait(static_cast<size_t>(id));
        prepared.fetch_add(1, std::memory_order_acq_rel);

        spins = 0;
        while(go_round.load(std::memory_order_acquire) < round) {
          spin_pause(spins);
        }

        notifier.commit_wait(static_cast<size_t>(id));
        completed.fetch_add(1, std::memory_order_release);
      }
    });
  }

  std::vector<std::thread> racers;
  racers.reserve(static_cast<size_t>(RACERS));

  for(int rid = 0; rid < RACERS; ++rid) {
    racers.emplace_back([&] {
      for(int round = 1; round <= MAX_ROUNDS; ++round) {
        unsigned spins = 0;

        while(armed_round.load(std::memory_order_acquire) < round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          spin_pause(spins);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // Poll tightly for the first committed waiter.  A notify_all at this
        // point is much more likely to race with a waiter that has published
        // itself on the stack but has not yet executed _park's kWaiting store.
        const auto poll_deadline =
          std::chrono::steady_clock::now() + std::chrono::milliseconds(2);

        for(;;) {
          if(notified_round.load(std::memory_order_acquire) >= round) {
            break;
          }

          const uint64_t state = peek_notifier_state(notifier);

          if((state & tf::NonblockingNotifier::STACK_MASK) !=
             tf::NonblockingNotifier::STACK_MASK) {
            break;
          }

          if(std::chrono::steady_clock::now() >= poll_deadline) {
            break;
          }

          // Keep this loop mostly hot.  Yield only occasionally to avoid
          // starving single-core systems completely.
          if((++spins & 0x3ffu) == 0) {
            std::this_thread::yield();
          }
        }

        if(notified_round.load(std::memory_order_acquire) < round) {
          notifier.notify_all();

          int observed = notified_round.load(std::memory_order_relaxed);
          while(observed < round &&
                !notified_round.compare_exchange_weak(
                  observed,
                  round,
                  std::memory_order_release,
                  std::memory_order_relaxed)) {
          }
        }
      }
    });
  }

  const auto global_deadline =
    std::chrono::steady_clock::now() + std::chrono::seconds(22);

  int last_round = 0;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() >= global_deadline) {
      break;
    }

    last_round = round;

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_release);
    completed.store(0, std::memory_order_release);

    start_round.store(round, std::memory_order_release);

    if(!wait_value_at_least(
         prepared,
         N,
         std::chrono::steady_clock::now() + std::chrono::seconds(3))) {
      fail("not all waiters reached prepare_wait");
    }

    if(notifier.num_waiters() != 0) {
      fail("prepare_wait created committed waiters before commit_wait");
    }

    // Arm the racing notifier threads first, then release all waiters into
    // commit_wait.  The racers will notify as soon as they observe a committed
    // waiter on the stack.
    armed_round.store(round, std::memory_order_release);
    go_round.store(round, std::memory_order_release);

    if(!wait_value_at_least(
         notified_round,
         round,
         std::chrono::steady_clock::now() + std::chrono::seconds(3))) {
      fail("racing notifier did not issue notify_all");
    }

    if(!wait_value_at_least(
         completed,
         N,
         std::chrono::steady_clock::now() + std::chrono::seconds(3))) {
      // A correct implementation does not need a second notification: the
      // original notify_all either consumes pre-waiters or wakes committed
      // waiters.  In the buggy implementation, a waiter popped while still
      // kNotSignaled is no longer reachable by the notifier and remains asleep.
      notifier.notify_all();

      if(wait_value_at_least(
           completed,
           N,
           std::chrono::steady_clock::now() + std::chrono::milliseconds(500))) {
        fail("waiters completed only after an extra notification");
      }

      fail("lost wake-up when notify_all raced with commit_wait/_park");
    }

    if(notifier.num_waiters() != 0) {
      fail("committed waiters remained after notify_all completed");
    }
  }

  stop.store(1, std::memory_order_release);
  start_round.store(MAX_ROUNDS + 1, std::memory_order_release);
  go_round.store(MAX_ROUNDS + 1, std::memory_order_release);
  armed_round.store(MAX_ROUNDS + 1, std::memory_order_release);

  for(auto& t : racers) {
    t.join();
  }

  for(auto& t : workers) {
    t.join();
  }

  (void)last_round;
  return 0;
}

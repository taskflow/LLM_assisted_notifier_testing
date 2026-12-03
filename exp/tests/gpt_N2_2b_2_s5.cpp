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

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  asm volatile("pause" ::: "memory");
#else
  asm volatile("" ::: "memory");
#endif
}

static inline void spin_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    cpu_relax();
    if((i & 2047u) == 2047u) {
      std::this_thread::yield();
    }
  }
}

int main() {

  using clock = std::chrono::steady_clock;

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 8;
  }

  // Oversubscribe a little to increase preemption in the prepare/recheck/commit
  // window, but cap the count to avoid false failures on small CI machines.
  size_t W = static_cast<size_t>(hc) * 2u;
  if(W < 8) {
    W = 8;
  }
  if(W > 32) {
    W = 32;
  }

  constexpr int MAX_ROUNDS = 1000000;
  constexpr auto RUN_BUDGET = std::chrono::seconds(20);
  constexpr auto ARM_WAIT = std::chrono::milliseconds(100);
  constexpr auto ROUND_TIMEOUT = std::chrono::seconds(3);

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> current_round {0};
  std::atomic<int> predicate_round {0};
  std::atomic<int> prepped {0};
  std::atomic<int> done {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> workers;
  workers.reserve(W);

  for(size_t id = 0; id < W; ++id) {
    workers.emplace_back([&, id] {

      int local_round = 0;

      for(;;) {

        int r = current_round.load(std::memory_order_acquire);
        while(r == local_round) {
          if(stop.load(std::memory_order_relaxed)) {
            return;
          }
          cpu_relax();
          r = current_round.load(std::memory_order_acquire);
        }

        if(r < 0 || stop.load(std::memory_order_relaxed)) {
          return;
        }

        local_round = r;

        // Standard two-phase wait protocol.  The predicate loads are relaxed
        // on purpose: the notifier protocol's fences are what should prevent
        // the lost wakeup when the notifier and waiter race.
        if(predicate_round.load(std::memory_order_relaxed) != r) {

          // Slightly spread the arrival times so each round covers a range of
          // interleavings instead of a single lock-step schedule.
          unsigned before =
            static_cast<unsigned>((static_cast<unsigned>(r) * 17u + static_cast<unsigned>(id) * 29u) & 127u);
          spin_delay(before);

          notifier.prepare_wait(id);

          prepped.fetch_add(1, std::memory_order_relaxed);

          // Enlarge the race window after prepare_wait and before the second
          // predicate check.  Some waiters yield here to make it more likely
          // that notification overlaps pre-waiting or commit transition.
          unsigned after =
            64u + static_cast<unsigned>(
              (static_cast<unsigned>(r) * 1103515245u +
               static_cast<unsigned>(id) * 12345u) & 4095u
            );

          if(((static_cast<unsigned>(r) + static_cast<unsigned>(id)) & 15u) == 0u) {
            std::this_thread::yield();
          }

          spin_delay(after);

          if(predicate_round.load(std::memory_order_relaxed) == r) {
            notifier.cancel_wait(id);
          }
          else {
            notifier.commit_wait(id);
          }
        }

        done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto test_begin = clock::now();

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    if(clock::now() - test_begin >= RUN_BUDGET) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    prepped.store(0, std::memory_order_relaxed);
    done.store(0, std::memory_order_relaxed);

    // predicate_round is intentionally left at r-1 from the prior round, so
    // waiters that observe this new round first see the predicate as false.
    current_round.store(r, std::memory_order_release);

    const auto arm_begin = clock::now();

    while(prepped.load(std::memory_order_relaxed) < static_cast<int>(W)) {
      if(clock::now() - arm_begin >= ARM_WAIT) {
        break;
      }
      cpu_relax();
    }

    const bool fully_armed =
      prepped.load(std::memory_order_relaxed) >= static_cast<int>(W);

    // Sweep notification timing.  Immediate notification stresses pre-waiters;
    // longer delays let some waiters proceed into commit_wait or park.
    switch(r & 7) {
      case 0:
        break;
      case 1:
        spin_delay(128);
        break;
      case 2:
        spin_delay(1024);
        break;
      case 3:
        std::this_thread::yield();
        break;
      case 4:
        std::this_thread::sleep_for(std::chrono::microseconds(1));
        break;
      case 5:
        spin_delay(8192);
        break;
      case 6:
        std::this_thread::sleep_for(std::chrono::microseconds(20));
        break;
      default:
        std::this_thread::yield();
        spin_delay(2048);
        break;
    }

    predicate_round.store(r, std::memory_order_relaxed);
    notifier.notify_all();

    const auto notify_time = clock::now();
    bool rescue_sent = false;

    while(done.load(std::memory_order_acquire) < static_cast<int>(W)) {

      const auto elapsed = clock::now() - notify_time;

      if(elapsed >= ROUND_TIMEOUT) {
        if(fully_armed) {
          std::fprintf(
            stderr,
            "Diagnostic: done=%d prepped=%d num_waiters=%zu W=%zu\n",
            done.load(std::memory_order_relaxed),
            prepped.load(std::memory_order_relaxed),
            notifier.num_waiters(),
            W
          );
          fail("lost wakeup: fully armed waiters did not complete after notify_all");
        }
        else {
          fail("round did not complete after notification");
        }
      }

      // If the round was not fully armed, this is not the targeted race; send
      // an extra notification after a while to avoid spending the whole budget
      // on an uninteresting scheduler delay.
      if(!fully_armed && !rescue_sent && elapsed > std::chrono::milliseconds(500)) {
        notifier.notify_all();
        rescue_sent = true;
      }

      std::this_thread::yield();
    }
  }

  stop.store(true, std::memory_order_relaxed);
  current_round.store(-1, std::memory_order_release);

  for(auto& t : workers) {
    t.join();
  }

  return 0;
}

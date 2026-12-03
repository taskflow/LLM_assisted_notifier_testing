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

constexpr int NWAITERS = 96;
constexpr int NNOTIFIERS = 4;
constexpr int ITERS_PER_WAITER = 1000;

constexpr auto TEST_BUDGET = std::chrono::seconds(22);
constexpr auto CASE_TIMEOUT = std::chrono::seconds(3);

inline bool timed_out(std::chrono::steady_clock::time_point deadline) {
  return std::chrono::steady_clock::now() >= deadline;
}

inline void spin_pause() {
  std::this_thread::yield();
}

void run_case(int mode) {
  tf::NonblockingNotifier notifier(NWAITERS);

  const int total_waits = NWAITERS * ITERS_PER_WAITER;

  std::atomic<int> started {0};
  std::atomic<int> completed {0};
  std::atomic<bool> go {false};
  std::atomic<bool> stop_notifiers {false};
  std::atomic<unsigned long long> notify_ops {0};

  std::vector<std::thread> workers;
  std::vector<std::thread> notifiers;

  workers.reserve(NWAITERS);
  notifiers.reserve(NNOTIFIERS);

  for(int n=0; n<NNOTIFIERS; ++n) {
    notifiers.emplace_back([&, n] {
      while(!go.load(std::memory_order_acquire)) {
        spin_pause();
      }

      while(!stop_notifiers.load(std::memory_order_acquire)) {
        auto k = notify_ops.fetch_add(1, std::memory_order_relaxed);

        // Vary the notification shape.  notify_all is deliberately frequent:
        // the bug is that _unpark can set kSignaled before the target waiter
        // executes _park, after which _park overwrites kSignaled with kWaiting.
        if(mode == 0) {
          if((k & 15u) == 0u) {
            notifier.notify_all();
          }
          else {
            notifier.notify_one();
          }
        }
        else if(mode == 1) {
          if((k & 3u) == 0u) {
            notifier.notify_n(3);
          }
          else if((k & 31u) == 0u) {
            notifier.notify_all();
          }
          else {
            notifier.notify_one();
          }
        }
        else {
          if((k & 1u) == 0u) {
            notifier.notify_all();
          }
          else {
            notifier.notify_n(7);
          }
        }

        if((k & 63u) == 0u) {
          spin_pause();
        }
      }

      // Cleanup notification for a correct implementation that may have a
      // waiter entering just as the notifier thread is asked to stop.
      notifier.notify_all();
    });
  }

  for(int i=0; i<NWAITERS; ++i) {
    workers.emplace_back([&, i] {
      started.fetch_add(1, std::memory_order_release);

      while(!go.load(std::memory_order_acquire)) {
        spin_pause();
      }

      for(int iter=0; iter<ITERS_PER_WAITER; ++iter) {
        if(mode == 1 && ((iter + i) & 31) == 0) {
          spin_pause();
        }

        notifier.prepare_wait(static_cast<size_t>(i));

        // Small timing perturbations keep the state mixed between pre-waiters,
        // newly committed waiters, and already parked waiters.  Unlike the old
        // test, this never waits for all waiters to become kWaiting.
        if(mode == 2 && ((iter * 17 + i) & 63) == 0) {
          spin_pause();
          spin_pause();
        }

        notifier.commit_wait(static_cast<size_t>(i));

        int c = completed.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(c > total_waits) {
          fail("more wait completions than expected");
        }
      }
    });
  }

  auto deadline = std::chrono::steady_clock::now() + CASE_TIMEOUT;

  while(started.load(std::memory_order_acquire) != NWAITERS) {
    if(timed_out(deadline)) {
      fail("timeout while starting worker threads");
    }
    spin_pause();
  }

  go.store(true, std::memory_order_release);

  deadline = std::chrono::steady_clock::now() + CASE_TIMEOUT;

  int last_completed = -1;
  auto last_progress = std::chrono::steady_clock::now();

  while(completed.load(std::memory_order_acquire) != total_waits) {
    int now_completed = completed.load(std::memory_order_acquire);

    if(now_completed != last_completed) {
      last_completed = now_completed;
      last_progress = std::chrono::steady_clock::now();
    }

    // Under continuous notifications a correct implementation should keep
    // making progress.  With the lost-wakeup bug, a waiter can be removed from
    // the notifier stack, have kSignaled overwritten by kWaiting, and then sleep
    // forever; later notifications cannot reach it.
    if(std::chrono::steady_clock::now() - last_progress > std::chrono::milliseconds(750)) {
      std::fprintf(
        stderr,
        "completed=%d total=%d num_waiters=%zu notify_ops=%llu\n",
        now_completed,
        total_waits,
        notifier.num_waiters(),
        notify_ops.load(std::memory_order_relaxed)
      );
      fail("waiter stopped making progress despite continuous notifications");
    }

    if(timed_out(deadline)) {
      std::fprintf(
        stderr,
        "completed=%d total=%d num_waiters=%zu notify_ops=%llu\n",
        now_completed,
        total_waits,
        notifier.num_waiters(),
        notify_ops.load(std::memory_order_relaxed)
      );
      fail("timeout waiting for all waiters to return");
    }

    spin_pause();
  }

  stop_notifiers.store(true, std::memory_order_release);

  for(auto& t : workers) {
    t.join();
  }

  for(auto& t : notifiers) {
    t.join();
  }

  if(completed.load(std::memory_order_acquire) != total_waits) {
    fail("final completion count is wrong");
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still reports waiters after all workers joined");
  }
}

}  // namespace

int main() {
  const auto stop = std::chrono::steady_clock::now() + TEST_BUDGET;

  int round = 1;

  while(std::chrono::steady_clock::now() + CASE_TIMEOUT < stop) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    run_case((round - 1) % 3);

    ++round;
  }

  return 0;
}

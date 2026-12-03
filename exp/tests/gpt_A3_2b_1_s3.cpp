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

using clock_type = std::chrono::steady_clock;

constexpr int NTHREADS = 32;
constexpr int MAX_ROUNDS = 100000;
constexpr auto GLOBAL_LIMIT = std::chrono::seconds(22);
constexpr auto PHASE_TIMEOUT = std::chrono::seconds(3);
constexpr auto PARK_DELAY = std::chrono::milliseconds(2);

void wait_exact(
  std::atomic<int>& value,
  int expected,
  const char* timeout_reason,
  const char* over_reason
) {
  const auto deadline = clock_type::now() + PHASE_TIMEOUT;

  for(;;) {
    const int v = value.load(std::memory_order_acquire);

    if(v == expected) {
      return;
    }

    if(v > expected) {
      fail(over_reason);
    }

    if(clock_type::now() >= deadline) {
      fail(timeout_reason);
    }

    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

void wait_num_waiters(tf::AtomicNotifier& notifier, size_t expected, const char* reason) {
  const auto deadline = clock_type::now() + PHASE_TIMEOUT;

  for(;;) {
    const size_t n = notifier.num_waiters();

    if(n == expected) {
      return;
    }

    if(clock_type::now() >= deadline) {
      fail(reason);
    }

    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

}  // namespace

int main() {
  tf::AtomicNotifier notifier(NTHREADS);

  std::atomic<int> current_round{0};
  std::atomic<int> commit_round{0};
  std::atomic<int> prepared{0};
  std::atomic<int> committing{0};
  std::atomic<int> woke{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> threads;
  threads.reserve(NTHREADS);

  for(int tid = 0; tid < NTHREADS; ++tid) {
    threads.emplace_back([&, tid] {
      int seen_round = 0;

      for(;;) {
        int r = current_round.load(std::memory_order_acquire);

        while(r == seen_round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          current_round.wait(r, std::memory_order_relaxed);
          r = current_round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        seen_round = r;

        notifier.prepare_wait(static_cast<size_t>(tid));

        prepared.fetch_add(1, std::memory_order_acq_rel);

        int cr = commit_round.load(std::memory_order_acquire);
        while(cr < r) {
          commit_round.wait(cr, std::memory_order_relaxed);
          cr = commit_round.load(std::memory_order_acquire);
        }

        committing.fetch_add(1, std::memory_order_acq_rel);

        notifier.commit_wait(static_cast<size_t>(tid));

        woke.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto global_deadline = clock_type::now() + GLOBAL_LIMIT;
  int completed_rounds = 0;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(clock_type::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_release);
    committing.store(0, std::memory_order_release);
    woke.store(0, std::memory_order_release);

    current_round.store(round, std::memory_order_release);
    current_round.notify_all();

    wait_exact(
      prepared,
      NTHREADS,
      "timeout waiting for all threads to prepare_wait",
      "too many threads reported prepare_wait"
    );

    wait_num_waiters(
      notifier,
      static_cast<size_t>(NTHREADS),
      "notifier did not record the expected prepared waiter count"
    );

    commit_round.store(round, std::memory_order_release);
    commit_round.notify_all();

    wait_exact(
      committing,
      NTHREADS,
      "timeout waiting for all threads to enter committed waiter state",
      "too many threads reported committed waiter state"
    );

    if(woke.load(std::memory_order_acquire) != 0) {
      fail("a waiter woke before any notification");
    }

    wait_num_waiters(
      notifier,
      static_cast<size_t>(NTHREADS),
      "notifier waiter count changed before notification"
    );

    // Give every thread time to pass from the call site into the atomic wait.
    // The test already forced every thread to call commit_wait before this point;
    // this delay makes the schedule strongly favor truly parked waiters too.
    std::this_thread::sleep_for(PARK_DELAY);

    if(woke.load(std::memory_order_acquire) != 0) {
      fail("a waiter woke before notification after parking delay");
    }

    if(notifier.num_waiters() != static_cast<size_t>(NTHREADS)) {
      fail("notifier waiter count is not exactly N immediately before notify");
    }

    if((round & 1) == 0) {
      notifier.notify_all();
    }
    else {
      for(int k = 0; k < NTHREADS; ++k) {
        notifier.notify_one();
      }
    }

    wait_exact(
      woke,
      NTHREADS,
      "timeout waiting for expected wakeups after notify",
      "more threads woke than expected"
    );

    if(woke.load(std::memory_order_acquire) != NTHREADS) {
      fail("wrong number of threads woke");
    }

    wait_num_waiters(
      notifier,
      0,
      "notifier waiter count did not return to zero after all wakeups"
    );

    if(woke.load(std::memory_order_acquire) != NTHREADS) {
      fail("wake count changed after all expected wakeups");
    }

    ++completed_rounds;
  }

  stop.store(true, std::memory_order_release);
  current_round.fetch_add(1, std::memory_order_acq_rel);
  commit_round.fetch_add(1, std::memory_order_acq_rel);
  current_round.notify_all();
  commit_round.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(completed_rounds <= 0) {
    fail("test completed zero rounds");
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier has waiters left at shutdown");
  }

  return 0;
}

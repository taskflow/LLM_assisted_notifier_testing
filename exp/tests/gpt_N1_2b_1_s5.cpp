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

enum class NotifyMode {
  all,
  one,
  half,
  all_but_one
};

clock_type::time_point short_deadline() {
  return clock_type::now() + std::chrono::seconds(3);
}

void check_timeout(clock_type::time_point deadline, const char* why) {
  if(clock_type::now() >= deadline) {
    fail(why);
  }
}

void run_round(size_t nwaiters, NotifyMode mode) {

  tf::NonblockingNotifier notifier(nwaiters);

  std::atomic<size_t> ready {0};
  std::atomic<bool> start {false};
  std::atomic<bool> may_wake {false};
  std::atomic<size_t> woke {0};

  std::vector<std::thread> threads;
  threads.reserve(nwaiters);

  for(size_t i = 0; i < nwaiters; ++i) {
    threads.emplace_back([&, i] {
      ready.fetch_add(1, std::memory_order_acq_rel);

      while(!start.load(std::memory_order_acquire)) {
        start.wait(false, std::memory_order_relaxed);
      }

      notifier.prepare_wait(i);
      notifier.commit_wait(i);

      if(!may_wake.load(std::memory_order_acquire)) {
        fail("waiter returned before notification");
      }

      size_t prev = woke.fetch_add(1, std::memory_order_acq_rel);
      if(prev >= nwaiters) {
        fail("more wakeups than waiters");
      }
    });
  }

  {
    auto deadline = short_deadline();
    while(ready.load(std::memory_order_acquire) != nwaiters) {
      check_timeout(deadline, "timeout waiting for threads to start");
      std::this_thread::yield();
    }
  }

  start.store(true, std::memory_order_release);
  start.notify_all();

  // Requirement 1: do not notify until every thread is a committed waiter.
  {
    auto deadline = short_deadline();
    while(notifier.num_waiters() != nwaiters) {
      if(woke.load(std::memory_order_acquire) != 0) {
        fail("waiter woke before any notification");
      }
      check_timeout(deadline, "timeout waiting for committed waiters");
      std::this_thread::yield();
    }
  }

  size_t expected = nwaiters;

  may_wake.store(true, std::memory_order_release);

  switch(mode) {
    case NotifyMode::all:
      expected = nwaiters;
      notifier.notify_all();
      break;

    case NotifyMode::one:
      expected = 1;
      notifier.notify_one();
      break;

    case NotifyMode::half:
      expected = nwaiters / 2;
      if(expected == 0) {
        expected = 1;
      }
      notifier.notify_n(expected);
      break;

    case NotifyMode::all_but_one:
      expected = nwaiters > 1 ? nwaiters - 1 : 1;
      notifier.notify_n(expected);
      break;
  }

  // Requirement 2 and 3: timeout on deadlock/lost wakeup, and verify exactly
  // the requested number of waiters is released by the first notification.
  {
    auto deadline = short_deadline();
    while(woke.load(std::memory_order_acquire) < expected) {
      if(woke.load(std::memory_order_acquire) > expected) {
        fail("too many threads woke after notification");
      }

      size_t nw = notifier.num_waiters();
      if(nw < nwaiters - expected) {
        fail("too many waiter states released after notification");
      }

      check_timeout(deadline, "timeout waiting for expected wakeups");
      std::this_thread::yield();
    }
  }

  if(woke.load(std::memory_order_acquire) != expected) {
    fail("wrong number of threads woke after notification");
  }

  if(notifier.num_waiters() != nwaiters - expected) {
    fail("wrong number of committed waiters after notification");
  }

  // Give an over-notification bug a chance to become visible before cleanup.
  for(size_t i = 0; i < 1000; ++i) {
    if(woke.load(std::memory_order_acquire) != expected) {
      fail("extra thread woke after expected count was reached");
    }
    if(notifier.num_waiters() != nwaiters - expected) {
      fail("waiter count changed after expected count was reached");
    }
    std::this_thread::yield();
  }

  if(expected < nwaiters) {
    notifier.notify_all();

    auto deadline = short_deadline();
    while(woke.load(std::memory_order_acquire) < nwaiters) {
      check_timeout(deadline, "cleanup notify_all timed out");
      std::this_thread::yield();
    }
  }

  for(auto& t : threads) {
    t.join();
  }

  if(woke.load(std::memory_order_acquire) != nwaiters) {
    fail("final wake count mismatch");
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still has committed waiters after all joins");
  }
}

}  // namespace

int main() {

  const auto stop_time = clock_type::now() + std::chrono::seconds(20);
  constexpr size_t MAX_ROUNDS = 3000;

  for(size_t round = 0; round < MAX_ROUNDS; ++round) {

    if(clock_type::now() >= stop_time) {
      break;
    }

    std::fprintf(stderr, "ROUND %zu\n", round);
    std::fflush(stderr);

    switch(round % 12) {
      case 0:
        run_round(1, NotifyMode::all);
        break;
      case 1:
        run_round(1, NotifyMode::one);
        break;
      case 2:
        run_round(1, NotifyMode::all);
        break;
      case 3:
        run_round(1, NotifyMode::one);
        break;
      case 4:
        run_round(1, NotifyMode::all);
        break;
      case 5:
        run_round(1, NotifyMode::one);
        break;
      case 6:
        run_round(2, NotifyMode::one);
        break;
      case 7:
        run_round(3, NotifyMode::half);
        break;
      case 8:
        run_round(4, NotifyMode::all_but_one);
        break;
      case 9:
        run_round(8, NotifyMode::one);
        break;
      case 10:
        run_round(16, NotifyMode::half);
        break;
      case 11:
        run_round(32, NotifyMode::all);
        break;
    }
  }

  return 0;
}

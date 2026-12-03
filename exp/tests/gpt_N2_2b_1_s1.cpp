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

int main() {
  using Clock = std::chrono::steady_clock;

  constexpr size_t N = 8;
  constexpr int MAX_ROUNDS = 100000;
  const auto MAX_RUNTIME = std::chrono::seconds(20);
  const auto PHASE_TIMEOUT = std::chrono::seconds(3);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> round{0};
  std::atomic<bool> stop{false};
  std::atomic<bool> predicate{false};
  std::atomic<int> woke{0};
  std::atomic<int> ready{0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t id = 0; id < N; ++id) {
    threads.emplace_back([&, id] {
      int seen = 0;
      ready.fetch_add(1, std::memory_order_release);

      for(;;) {
        int r = round.load(std::memory_order_acquire);
        while(r == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          round.wait(seen, std::memory_order_acquire);
          r = round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        seen = r;

        if(predicate.load(std::memory_order_seq_cst)) {
          fail("predicate was true at the start of a wait round");
        }

        notifier.prepare_wait(id);

        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(id);
          fail("waiter observed notification before all waiters were committed");
        }

        notifier.commit_wait(id);

        int n = woke.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(n > static_cast<int>(N)) {
          fail("more wake completions than waiter threads");
        }
      }
    });
  }

  {
    const auto deadline = Clock::now() + PHASE_TIMEOUT;
    while(ready.load(std::memory_order_acquire) != static_cast<int>(N)) {
      if(Clock::now() > deadline) {
        fail("worker threads did not start before timeout");
      }
      std::this_thread::yield();
    }
  }

  const auto test_begin = Clock::now();

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(Clock::now() - test_begin > MAX_RUNTIME) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    predicate.store(false, std::memory_order_seq_cst);
    woke.store(0, std::memory_order_release);

    round.store(r, std::memory_order_release);
    round.notify_all();

    {
      const auto deadline = Clock::now() + PHASE_TIMEOUT;
      while(notifier.num_waiters() != N) {
        if(woke.load(std::memory_order_acquire) != 0) {
          fail("a thread woke before any notification was issued");
        }
        if(Clock::now() > deadline) {
          fail("not all threads reached committed waiter state before timeout");
        }
        std::this_thread::yield();
      }
    }

    if(woke.load(std::memory_order_acquire) != 0) {
      fail("a thread woke before notification after all waiters committed");
    }

    size_t expected = 0;
    switch(r % 4) {
      case 0:
        expected = N;
        predicate.store(true, std::memory_order_seq_cst);
        notifier.notify_all();
        break;
      case 1:
        expected = 1;
        predicate.store(true, std::memory_order_seq_cst);
        notifier.notify_one();
        break;
      case 2:
        expected = 3;
        predicate.store(true, std::memory_order_seq_cst);
        notifier.notify_n(expected);
        break;
      default:
        expected = N - 1;
        predicate.store(true, std::memory_order_seq_cst);
        notifier.notify_n(expected);
        break;
    }

    {
      const auto deadline = Clock::now() + PHASE_TIMEOUT;
      const size_t expected_remaining = N - expected;

      for(;;) {
        const int c = woke.load(std::memory_order_acquire);
        const size_t remaining = notifier.num_waiters();

        if(c > static_cast<int>(expected)) {
          fail("too many threads woke after first notification");
        }

        if(remaining < expected_remaining) {
          fail("too many threads left the committed waiter set after first notification");
        }

        if(c == static_cast<int>(expected) && remaining == expected_remaining) {
          break;
        }

        if(Clock::now() > deadline) {
          if(remaining > expected_remaining) {
            fail("timeout: too few committed waiters were notified");
          }
          fail("timeout: notified waiters did not return from commit_wait");
        }

        std::this_thread::yield();
      }
    }

    if(expected < N) {
      notifier.notify_all();

      const auto deadline = Clock::now() + PHASE_TIMEOUT;
      for(;;) {
        const int c = woke.load(std::memory_order_acquire);
        const size_t remaining = notifier.num_waiters();

        if(c > static_cast<int>(N)) {
          fail("too many threads woke during cleanup notification");
        }

        if(c == static_cast<int>(N) && remaining == 0) {
          break;
        }

        if(Clock::now() > deadline) {
          fail("timeout: cleanup notify_all did not wake all remaining waiters");
        }

        std::this_thread::yield();
      }
    }
    else {
      if(notifier.num_waiters() != 0) {
        fail("notify_all left committed waiters behind");
      }
      if(woke.load(std::memory_order_acquire) != static_cast<int>(N)) {
        fail("notify_all woke an unexpected number of threads");
      }
    }
  }

  stop.store(true, std::memory_order_release);
  round.fetch_add(1, std::memory_order_release);
  round.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

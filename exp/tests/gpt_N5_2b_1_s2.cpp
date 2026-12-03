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
  using clock = std::chrono::steady_clock;

  const unsigned hc = std::thread::hardware_concurrency();
  size_t N = hc ? static_cast<size_t>(hc) * 4u : 128u;
  if(N < 64u) {
    N = 64u;
  }
  if(N > 256u) {
    N = 256u;
  }

  const int MAX_ROUNDS = 1000;
  const auto global_deadline = clock::now() + std::chrono::seconds(22);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> current_round {-1};
  std::atomic<bool> stop {false};
  std::atomic<bool> predicate {false};
  std::atomic<int> woke {0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t i=0; i<N; ++i) {
    threads.emplace_back([&, i] {
      for(int r=0; r<MAX_ROUNDS; ++r) {
        while(current_round.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        notifier.prepare_wait(i);

        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(i);
          fail("predicate was true before waiter committed");
        }

        notifier.commit_wait(i);

        int after = woke.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(after > static_cast<int>(N)) {
          fail("more threads woke than exist");
        }
      }
    });
  }

  int rounds_run = 0;

  for(int r=0; r<MAX_ROUNDS; ++r) {
    if(clock::now() + std::chrono::seconds(4) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    woke.store(0, std::memory_order_seq_cst);
    predicate.store(false, std::memory_order_seq_cst);
    current_round.store(r, std::memory_order_release);

    {
      const auto deadline = clock::now() + std::chrono::seconds(2);
      while(true) {
        const int w = woke.load(std::memory_order_acquire);
        if(w != 0) {
          fail("thread woke before notification");
        }

        const size_t committed = notifier.num_waiters();
        if(committed == N) {
          break;
        }
        if(committed > N) {
          fail("notifier reports too many committed waiters");
        }

        if(clock::now() >= deadline) {
          std::fprintf(stderr, "committed=%zu expected=%zu\n", committed, N);
          fail("timeout waiting for all threads to enter committed waiter state");
        }

        std::this_thread::yield();
      }
    }

    if(woke.load(std::memory_order_acquire) != 0) {
      fail("thread woke before notify_all");
    }

    predicate.store(true, std::memory_order_seq_cst);
    notifier.notify_all();

    {
      const int expected = static_cast<int>(N);
      const auto deadline = clock::now() + std::chrono::seconds(2);

      while(true) {
        const int w = woke.load(std::memory_order_acquire);

        if(w == expected) {
          break;
        }
        if(w > expected) {
          std::fprintf(stderr, "woke=%d expected=%d\n", w, expected);
          fail("too many threads woke");
        }

        if(clock::now() >= deadline) {
          std::fprintf(stderr, "woke=%d expected=%d\n", w, expected);
          fail("timeout waiting for notify_all to wake all committed waiters");
        }

        std::this_thread::yield();
      }

      if(woke.load(std::memory_order_acquire) != expected) {
        fail("wrong number of threads woke");
      }
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier still reports committed waiters after all expected wakeups");
    }

    ++rounds_run;
  }

  if(rounds_run == 0) {
    fail("test did not run any rounds");
  }

  stop.store(true, std::memory_order_release);
  current_round.store(MAX_ROUNDS, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier has waiters at end of test");
  }

  return 0;
}

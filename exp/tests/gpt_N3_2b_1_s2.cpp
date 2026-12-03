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

  unsigned hc = std::thread::hardware_concurrency();
  size_t N = hc ? static_cast<size_t>(hc) : 8;
  if(N < 4) {
    N = 4;
  }
  if(N > 16) {
    N = 16;
  }

  constexpr int ROUNDS = 1000;
  constexpr auto TIMEOUT = std::chrono::seconds(3);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> current_round{-1};
  std::atomic<bool> predicate{false};
  std::atomic<int> wake_count{0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t wid = 0; wid < N; ++wid) {
    threads.emplace_back([&, wid] {
      for(int r = 0; r < ROUNDS; ++r) {
        while(current_round.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }

        if(current_round.load(std::memory_order_acquire) != r) {
          fail("worker missed a round");
        }

        if(predicate.load(std::memory_order_seq_cst)) {
          fail("predicate was true before waiter started");
        }

        notifier.prepare_wait(wid);

        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(wid);
          fail("predicate changed before all waiters committed");
        }

        notifier.commit_wait(wid);

        if(!predicate.load(std::memory_order_seq_cst)) {
          fail("waiter woke while predicate was still false");
        }

        int v = wake_count.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(v > static_cast<int>(N)) {
          fail("more waiters woke than exist in the round");
        }

        while(current_round.load(std::memory_order_acquire) == r) {
          std::this_thread::yield();
        }
      }
    });
  }

  for(int r = 0; r < ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    predicate.store(false, std::memory_order_seq_cst);
    wake_count.store(0, std::memory_order_seq_cst);
    current_round.store(r, std::memory_order_release);

    {
      auto deadline = clock::now() + TIMEOUT;
      for(;;) {
        size_t nw = notifier.num_waiters();
        if(nw == N) {
          break;
        }

        if(wake_count.load(std::memory_order_acquire) != 0) {
          fail("a waiter woke before notification");
        }

        if(clock::now() > deadline) {
          fail("timeout waiting for all threads to enter committed waiter state");
        }

        std::this_thread::yield();
      }
    }

    if(wake_count.load(std::memory_order_acquire) != 0) {
      fail("wake count was nonzero before notification");
    }

    predicate.store(true, std::memory_order_seq_cst);

    if((r & 1) == 0) {
      notifier.notify_all();

      auto deadline = clock::now() + TIMEOUT;
      for(;;) {
        int v = wake_count.load(std::memory_order_acquire);

        if(v > static_cast<int>(N)) {
          fail("notify_all woke more than the expected number of threads");
        }

        if(v == static_cast<int>(N)) {
          break;
        }

        if(clock::now() > deadline) {
          fail("timeout waiting for notify_all wakeups; possible lost wakeup");
        }

        std::this_thread::yield();
      }
    }
    else {
      for(size_t k = 1; k <= N; ++k) {
        int before = wake_count.load(std::memory_order_acquire);
        if(before != static_cast<int>(k - 1)) {
          if(before > static_cast<int>(k - 1)) {
            fail("too many threads woke before the next notify_one");
          }
          fail("wake count was below expected before notify_one");
        }

        notifier.notify_one();

        auto deadline = clock::now() + TIMEOUT;
        for(;;) {
          int v = wake_count.load(std::memory_order_acquire);

          if(v > static_cast<int>(k)) {
            fail("notify_one woke more than one additional thread");
          }

          if(v == static_cast<int>(k)) {
            break;
          }

          if(clock::now() > deadline) {
            fail("timeout waiting for notify_one wakeup; possible lost wakeup");
          }

          std::this_thread::yield();
        }
      }
    }

    {
      auto deadline = clock::now() + TIMEOUT;
      for(;;) {
        if(notifier.num_waiters() == 0) {
          break;
        }

        if(clock::now() > deadline) {
          fail("all expected threads woke, but notifier still reports waiters");
        }

        std::this_thread::yield();
      }
    }
  }

  current_round.store(ROUNDS, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

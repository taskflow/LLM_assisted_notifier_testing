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
  using namespace std::chrono;

  constexpr size_t N = 32;
  constexpr int MAX_ROUNDS = 5000;
  constexpr auto ROUND_START_LIMIT = seconds(15);
  constexpr auto WAIT_TIMEOUT = seconds(2);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> current_round{-1};
  std::atomic<bool> stop{false};
  std::atomic<bool> predicate{false};
  std::atomic<int> awake{0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t wid = 0; wid < N; ++wid) {
    threads.emplace_back([&, wid] {
      int last_round = -1;

      for(;;) {
        int r = current_round.load(std::memory_order_seq_cst);
        while(r == last_round) {
          if(stop.load(std::memory_order_seq_cst)) {
            return;
          }
          std::this_thread::yield();
          r = current_round.load(std::memory_order_seq_cst);
        }

        if(stop.load(std::memory_order_seq_cst)) {
          return;
        }

        notifier.prepare_wait(wid);

        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(wid);
          fail("worker observed predicate before committing wait");
        }

        notifier.commit_wait(wid);

        if(!predicate.load(std::memory_order_seq_cst)) {
          fail("worker woke while predicate was still false");
        }

        int n = awake.fetch_add(1, std::memory_order_seq_cst) + 1;
        if(n > static_cast<int>(N)) {
          fail("more threads woke than exist in the round");
        }

        last_round = r;
      }
    });
  }

  const auto test_begin = steady_clock::now();

  auto short_pause = [] {
    std::this_thread::yield();
    std::this_thread::sleep_for(microseconds(50));
  };

  auto wait_until = [&](auto&& pred, const char* why) {
    const auto deadline = steady_clock::now() + WAIT_TIMEOUT;
    while(!pred()) {
      int a = awake.load(std::memory_order_seq_cst);
      if(a < 0 || a > static_cast<int>(N)) {
        fail("invalid wake count");
      }
      if(steady_clock::now() >= deadline) {
        fail(why);
      }
      short_pause();
    }
  };

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(steady_clock::now() - test_begin >= ROUND_START_LIMIT) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    predicate.store(false, std::memory_order_seq_cst);
    awake.store(0, std::memory_order_seq_cst);

    current_round.store(round, std::memory_order_seq_cst);

    wait_until([&] {
      if(awake.load(std::memory_order_seq_cst) != 0) {
        fail("thread woke before notification");
      }
      return notifier.num_waiters() == N;
    }, "timeout waiting for all threads to enter committed waiter state");

    if(awake.load(std::memory_order_seq_cst) != 0) {
      fail("thread woke before notification");
    }

    if(notifier.num_waiters() != N) {
      fail("not all threads were committed before notification");
    }

    predicate.store(true, std::memory_order_seq_cst);

    switch(round % 3) {
      case 0: {
        notifier.notify_all();

        wait_until([&] {
          return awake.load(std::memory_order_seq_cst) == static_cast<int>(N);
        }, "notify_all lost a wakeup");

        if(awake.load(std::memory_order_seq_cst) != static_cast<int>(N)) {
          fail("notify_all woke the wrong number of threads");
        }
      } break;

      case 1: {
        notifier.notify_one();

        wait_until([&] {
          int a = awake.load(std::memory_order_seq_cst);
          if(a > 1) {
            fail("notify_one woke more than one thread");
          }
          return a == 1;
        }, "notify_one lost a wakeup");

        std::this_thread::sleep_for(milliseconds(1));

        if(awake.load(std::memory_order_seq_cst) != 1) {
          fail("notify_one woke the wrong number of threads");
        }

        notifier.notify_all();

        wait_until([&] {
          return awake.load(std::memory_order_seq_cst) == static_cast<int>(N);
        }, "cleanup notify_all lost a wakeup");

        if(awake.load(std::memory_order_seq_cst) != static_cast<int>(N)) {
          fail("cleanup notify_all woke the wrong number of threads");
        }
      } break;

      case 2: {
        for(size_t i = 0; i < N; ++i) {
          notifier.notify_one();
        }

        wait_until([&] {
          return awake.load(std::memory_order_seq_cst) == static_cast<int>(N);
        }, "repeated notify_one lost a wakeup");

        if(awake.load(std::memory_order_seq_cst) != static_cast<int>(N)) {
          fail("repeated notify_one woke the wrong number of threads");
        }
      } break;
    }

    wait_until([&] {
      return notifier.num_waiters() == 0;
    }, "notifier still reports committed waiters after waking all threads");
  }

  stop.store(true, std::memory_order_seq_cst);

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("test finished with committed waiters still present");
  }

  return 0;
}

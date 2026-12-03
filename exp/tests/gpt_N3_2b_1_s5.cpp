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

#include <barrier>

int main() {
  using clock = std::chrono::steady_clock;

  constexpr size_t N = 16;
  constexpr int MAX_ROUNDS = 10000;

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> woke {0};
  std::atomic<bool> stop {false};

  std::barrier start_round(static_cast<std::ptrdiff_t>(N + 1));
  std::barrier finish_round(static_cast<std::ptrdiff_t>(N + 1));

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t id = 0; id < N; ++id) {
    threads.emplace_back([&, id] {
      for(;;) {
        start_round.arrive_and_wait();

        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        notifier.prepare_wait(id);
        notifier.commit_wait(id);

        int now = woke.fetch_add(1, std::memory_order_seq_cst) + 1;
        if(now > static_cast<int>(N)) {
          fail("more threads woke than were waiting");
        }

        finish_round.arrive_and_wait();
      }
    });
  }

  const auto test_begin = clock::now();
  const auto soft_deadline = test_begin + std::chrono::seconds(20);
  const auto hard_deadline = test_begin + std::chrono::seconds(24);

  auto per_wait_deadline = [&] {
    auto d = clock::now() + std::chrono::seconds(4);
    return d < hard_deadline ? d : hard_deadline;
  };

  auto wait_for_all_committed = [&] {
    const auto deadline = per_wait_deadline();

    for(;;) {
      if(woke.load(std::memory_order_seq_cst) != 0) {
        fail("a waiter woke before any notification");
      }

      size_t nw = notifier.num_waiters();
      if(nw == N) {
        return;
      }
      if(nw > N) {
        fail("num_waiters returned an impossible value");
      }

      if(clock::now() >= deadline) {
        fail("timeout waiting for all threads to reach committed waiter state");
      }

      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  };

  auto wait_for_exact_wake_count = [&](int expected, const char* timeout_reason) {
    const auto deadline = per_wait_deadline();

    for(;;) {
      int n = woke.load(std::memory_order_seq_cst);

      if(n > expected) {
        fail("too many threads woke for the number of notifications issued");
      }
      if(n == expected) {
        return;
      }

      if(clock::now() >= deadline) {
        fail(timeout_reason);
      }

      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  };

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(clock::now() >= soft_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    woke.store(0, std::memory_order_seq_cst);

    start_round.arrive_and_wait();

    wait_for_all_committed();

    switch(round % 4) {
      case 0: {
        notifier.notify_all();
        wait_for_exact_wake_count(static_cast<int>(N),
                                  "timeout after notify_all; lost wakeup or deadlock");
      } break;

      case 1: {
        for(size_t i = 0; i < N; ++i) {
          notifier.notify_one();
        }
        wait_for_exact_wake_count(static_cast<int>(N),
                                  "timeout after N notify_one calls; lost wakeup or deadlock");
      } break;

      case 2: {
        constexpr int first_wave = static_cast<int>(N / 2);

        for(int i = 0; i < first_wave; ++i) {
          notifier.notify_one();
        }

        wait_for_exact_wake_count(first_wave,
                                  "timeout after first partial notify_one wave");

        const auto quiet_until = clock::now() + std::chrono::microseconds(200);
        while(clock::now() < quiet_until) {
          int n = woke.load(std::memory_order_seq_cst);
          if(n != first_wave) {
            fail("wrong number of threads woke after a partial notification wave");
          }
          std::this_thread::yield();
        }

        for(size_t i = static_cast<size_t>(first_wave); i < N; ++i) {
          notifier.notify_one();
        }

        wait_for_exact_wake_count(static_cast<int>(N),
                                  "timeout after second partial notify_one wave");
      } break;

      default: {
        for(size_t i = 0; i < N; ++i) {
          notifier.notify_n(1);
        }
        wait_for_exact_wake_count(static_cast<int>(N),
                                  "timeout after N notify_n(1) calls; lost wakeup or deadlock");
      } break;
    }

    finish_round.arrive_and_wait();
  }

  stop.store(true, std::memory_order_release);
  start_round.arrive_and_wait();

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

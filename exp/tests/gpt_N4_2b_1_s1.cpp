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

using Clock = std::chrono::steady_clock;

static Clock::time_point min_time(Clock::time_point a, Clock::time_point b) {
  return a < b ? a : b;
}

static void pause_brief(unsigned& spins) {
  if(spins < 1000) {
    ++spins;
    std::this_thread::yield();
  }
  else {
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

static void wait_until_armed(
  tf::NonblockingNotifier& notifier,
  std::atomic<int>& woke,
  int expected_waiters,
  Clock::time_point deadline
) {
  unsigned spins = 0;
  for(;;) {
    const int w = woke.load(std::memory_order_acquire);
    if(w != 0) {
      fail("a waiter returned before any notification");
    }

    const int n = static_cast<int>(notifier.num_waiters());
    if(n > expected_waiters) {
      fail("more waiters committed than threads started");
    }
    if(n == expected_waiters) {
      return;
    }

    if(Clock::now() >= deadline) {
      fail("timeout while forcing threads into committed waiter state");
    }
    pause_brief(spins);
  }
}

static void wait_after_notify(
  tf::NonblockingNotifier& notifier,
  std::atomic<int>& woke,
  int expected_woke,
  int expected_waiters,
  Clock::time_point deadline
) {
  unsigned spins = 0;
  for(;;) {
    const int w = woke.load(std::memory_order_acquire);
    const int n = static_cast<int>(notifier.num_waiters());

    if(w > expected_woke) {
      fail("more threads woke than expected");
    }
    if(n < expected_waiters) {
      fail("more waiters were released than expected");
    }
    if(w == expected_woke && n == expected_waiters) {
      return;
    }

    if(Clock::now() >= deadline) {
      fail("timeout waiting for expected wakeups");
    }
    pause_brief(spins);
  }
}

static void join_all(std::vector<std::thread>& threads) {
  for(auto& t : threads) {
    if(t.joinable()) {
      t.join();
    }
  }
}

static void run_round(int round, Clock::time_point global_deadline) {
  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  constexpr int N = 24;

  tf::NonblockingNotifier notifier(N);
  std::atomic<int> woke {0};
  std::vector<std::thread> threads;
  threads.reserve(N);

  for(int i = 0; i < N; ++i) {
    const size_t wid = static_cast<size_t>(i);
    threads.emplace_back([&notifier, &woke, wid] {
      notifier.prepare_wait(wid);
      notifier.commit_wait(wid);
      woke.fetch_add(1, std::memory_order_release);
    });

    wait_until_armed(
      notifier,
      woke,
      i + 1,
      min_time(Clock::now() + std::chrono::seconds(2), global_deadline)
    );
  }

  wait_after_notify(
    notifier,
    woke,
    0,
    N,
    min_time(Clock::now() + std::chrono::seconds(1), global_deadline)
  );

  switch(round % 4) {
    case 0: {
      notifier.notify_all();
      wait_after_notify(
        notifier,
        woke,
        N,
        0,
        min_time(Clock::now() + std::chrono::seconds(2), global_deadline)
      );
      break;
    }

    case 1: {
      constexpr int K = N / 2;
      notifier.notify_n(K);
      wait_after_notify(
        notifier,
        woke,
        K,
        N - K,
        min_time(Clock::now() + std::chrono::seconds(2), global_deadline)
      );

      notifier.notify_all();
      wait_after_notify(
        notifier,
        woke,
        N,
        0,
        min_time(Clock::now() + std::chrono::seconds(2), global_deadline)
      );
      break;
    }

    case 2: {
      for(int k = 1; k <= N; ++k) {
        notifier.notify_one();
        wait_after_notify(
          notifier,
          woke,
          k,
          N - k,
          min_time(Clock::now() + std::chrono::seconds(2), global_deadline)
        );
      }
      break;
    }

    case 3: {
      constexpr int K = N - 1;
      notifier.notify_n(K);
      wait_after_notify(
        notifier,
        woke,
        K,
        N - K,
        min_time(Clock::now() + std::chrono::seconds(2), global_deadline)
      );

      notifier.notify_one();
      wait_after_notify(
        notifier,
        woke,
        N,
        0,
        min_time(Clock::now() + std::chrono::seconds(2), global_deadline)
      );
      break;
    }
  }

  join_all(threads);

  if(woke.load(std::memory_order_acquire) != N) {
    fail("joined with an unexpected number of awakened threads");
  }
  if(notifier.num_waiters() != 0) {
    fail("notifier still has committed waiters after all threads joined");
  }
}

int main() {
  const auto global_deadline = Clock::now() + std::chrono::seconds(22);
  constexpr int MAX_ROUNDS = 200;

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(Clock::now() + std::chrono::milliseconds(500) >= global_deadline) {
      break;
    }
    run_round(round, global_deadline);
  }

  return 0;
}

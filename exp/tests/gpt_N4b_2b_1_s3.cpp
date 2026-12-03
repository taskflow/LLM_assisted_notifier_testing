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

static void pause_a_bit(int& spins) {
  if(spins++ < 1000) {
    std::this_thread::yield();
  }
  else {
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

static Clock::time_point stage_deadline(Clock::time_point global_deadline) {
  auto local = Clock::now() + std::chrono::seconds(4);
  return local < global_deadline ? local : global_deadline;
}

static void wait_atomic_exact(
  std::atomic<int>& value,
  int expected,
  Clock::time_point deadline,
  const char* timeout_reason,
  const char* too_many_reason
) {
  int spins = 0;
  for(;;) {
    int v = value.load(std::memory_order_acquire);
    if(v == expected) {
      return;
    }
    if(v > expected) {
      fail(too_many_reason);
    }
    if(Clock::now() >= deadline) {
      fail(timeout_reason);
    }
    pause_a_bit(spins);
  }
}

static void force_all_committed(
  tf::NonblockingNotifier& notifier,
  std::atomic<int>& woken,
  size_t expected,
  Clock::time_point deadline
) {
  int spins = 0;
  for(;;) {
    if(woken.load(std::memory_order_acquire) != 0) {
      fail("a waiter returned from commit_wait before any notification");
    }

    if(notifier.num_waiters() == expected) {
      return;
    }

    if(Clock::now() >= deadline) {
      fail("not all threads reached the committed waiter state before timeout");
    }

    pause_a_bit(spins);
  }
}

static void join_all(std::vector<std::thread>& threads) {
  for(auto& t : threads) {
    if(t.joinable()) {
      t.join();
    }
  }
}

static void run_round(int mode, Clock::time_point global_deadline) {
  constexpr size_t W = 32;
  constexpr int WI = static_cast<int>(W);

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> ready {0};
  std::atomic<int> woken {0};
  std::atomic<bool> start {false};

  std::vector<std::thread> threads;
  threads.reserve(W);

  for(size_t i = 0; i < W; ++i) {
    threads.emplace_back([&, i] {
      ready.fetch_add(1, std::memory_order_release);

      while(!start.load(std::memory_order_acquire)) {
        start.wait(false, std::memory_order_relaxed);
      }

      notifier.prepare_wait(i);
      notifier.commit_wait(i);

      int old = woken.fetch_add(1, std::memory_order_acq_rel);
      if(old < 0 || old >= WI) {
        fail("wake count exceeded the number of waiter threads");
      }
    });
  }

  wait_atomic_exact(
    ready,
    WI,
    stage_deadline(global_deadline),
    "worker threads did not all start before timeout",
    "too many worker threads reported ready"
  );

  start.store(true, std::memory_order_release);
  start.notify_all();

  force_all_committed(
    notifier,
    woken,
    W,
    stage_deadline(global_deadline)
  );

  if(mode == 0) {
    notifier.notify_all();

    if(notifier.num_waiters() != 0) {
      fail("notify_all returned but left committed waiters behind");
    }

    wait_atomic_exact(
      woken,
      WI,
      stage_deadline(global_deadline),
      "notify_all lost a wakeup or deadlocked",
      "notify_all woke more threads than exist"
    );
  }
  else if(mode == 1) {
    constexpr int K = WI / 2;

    notifier.notify_n(static_cast<size_t>(K));

    size_t remaining = notifier.num_waiters();
    if(remaining != W - static_cast<size_t>(K)) {
      fail("notify_n woke an unexpected number of committed waiters");
    }

    wait_atomic_exact(
      woken,
      K,
      stage_deadline(global_deadline),
      "notify_n did not wake the expected number of threads before timeout",
      "notify_n woke too many threads"
    );

    remaining = notifier.num_waiters();
    if(remaining != W - static_cast<size_t>(K)) {
      fail("waiter count changed unexpectedly after notify_n");
    }

    notifier.notify_all();

    if(notifier.num_waiters() != 0) {
      fail("final notify_all after notify_n left committed waiters behind");
    }

    wait_atomic_exact(
      woken,
      WI,
      stage_deadline(global_deadline),
      "final notify_all after notify_n lost a wakeup or deadlocked",
      "final notify_all after notify_n woke too many threads"
    );
  }
  else {
    for(int expected = 1; expected <= WI; ++expected) {
      notifier.notify_one();

      size_t remaining = notifier.num_waiters();
      if(remaining != W - static_cast<size_t>(expected)) {
        fail("notify_one woke an unexpected number of committed waiters");
      }

      wait_atomic_exact(
        woken,
        expected,
        stage_deadline(global_deadline),
        "notify_one lost a wakeup or deadlocked",
        "notify_one woke too many threads"
      );
    }
  }

  if(woken.load(std::memory_order_acquire) != WI) {
    fail("wrong final wake count");
  }

  join_all(threads);

  if(notifier.num_waiters() != 0) {
    fail("round ended with committed waiters still registered");
  }
}

int main() {
  constexpr int MAX_ROUNDS = 1000;

  auto global_deadline = Clock::now() + std::chrono::seconds(20);

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(Clock::now() + std::chrono::seconds(5) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    run_round(round % 3, global_deadline);
  }

  return 0;
}

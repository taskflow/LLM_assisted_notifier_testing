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

static std::chrono::steady_clock::time_point g_deadline;

template <typename Pred>
static void wait_until_or_fail(Pred pred, const char* why) {
  auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
  if (end > g_deadline) {
    end = g_deadline;
  }

  int spins = 0;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= end) {
      fail(why);
    }
    if ((++spins & 127) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    else {
      std::this_thread::yield();
    }
  }
}

enum NotifyKind {
  NOTIFY_ONE,
  NOTIFY_N,
  NOTIFY_ALL
};

static void run_round(int round, size_t N, NotifyKind kind, size_t expected) {

  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> ready {0};
  std::atomic<int> go {0};
  std::atomic<int> woke {0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for (size_t i = 0; i < N; ++i) {
    threads.emplace_back([&, i] {
      ready.fetch_add(1, std::memory_order_release);

      while (go.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(i);
      notifier.commit_wait(i);

      woke.fetch_add(1, std::memory_order_acq_rel);
    });
  }

  wait_until_or_fail(
    [&] {
      return ready.load(std::memory_order_acquire) == static_cast<int>(N);
    },
    "timeout waiting for worker threads to start"
  );

  go.store(1, std::memory_order_release);

  wait_until_or_fail(
    [&] {
      if (woke.load(std::memory_order_acquire) != 0) {
        fail("waiter woke before notification");
      }
      return notifier.num_waiters() == N;
    },
    "timeout waiting for all threads to enter committed waiter state"
  );

  if (woke.load(std::memory_order_acquire) != 0) {
    fail("waiter woke before notification");
  }

  switch (kind) {
    case NOTIFY_ONE:
      notifier.notify_one();
      break;
    case NOTIFY_N:
      notifier.notify_n(expected);
      break;
    case NOTIFY_ALL:
      notifier.notify_all();
      break;
  }

  const size_t remaining_after_notify = notifier.num_waiters();
  if (remaining_after_notify != N - expected) {
    fail("wrong number of committed waiters after notify");
  }

  wait_until_or_fail(
    [&] {
      int w = woke.load(std::memory_order_acquire);
      if (w > static_cast<int>(expected)) {
        fail("too many threads woke after notify");
      }
      return w == static_cast<int>(expected);
    },
    "timeout waiting for expected notified threads to wake"
  );

  auto observe_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
  while (std::chrono::steady_clock::now() < observe_until) {
    if (woke.load(std::memory_order_acquire) != static_cast<int>(expected)) {
      fail("unexpected extra thread woke before cleanup");
    }
    if (notifier.num_waiters() != N - expected) {
      fail("waiter count changed unexpectedly before cleanup");
    }
    std::this_thread::yield();
  }

  if (expected < N) {
    notifier.notify_all();

    if (notifier.num_waiters() != 0) {
      fail("cleanup notify_all did not release all remaining waiters");
    }

    wait_until_or_fail(
      [&] {
        int w = woke.load(std::memory_order_acquire);
        if (w > static_cast<int>(N)) {
          fail("more threads woke than exist");
        }
        return w == static_cast<int>(N);
      },
      "timeout during cleanup notify_all"
    );
  }

  for (auto& t : threads) {
    t.join();
  }

  if (woke.load(std::memory_order_acquire) != static_cast<int>(N)) {
    fail("wrong final number of woken threads");
  }

  if (notifier.num_waiters() != 0) {
    fail("waiters remain after all threads joined");
  }
}

int main() {

  const auto start = std::chrono::steady_clock::now();
  g_deadline = start + std::chrono::seconds(23);

  const int MAX_ROUNDS = 300;

  for (int round = 0; round < MAX_ROUNDS; ++round) {

    if (std::chrono::steady_clock::now() + std::chrono::milliseconds(5500) >= g_deadline) {
      break;
    }

    switch (round % 8) {
      case 0:
        run_round(round, 2, NOTIFY_ONE, 1);
        break;
      case 1:
        run_round(round, 3, NOTIFY_N, 2);
        break;
      case 2:
        run_round(round, 8, NOTIFY_ALL, 8);
        break;
      case 3:
        run_round(round, 16, NOTIFY_N, 1);
        break;
      case 4:
        run_round(round, 31, NOTIFY_ALL, 31);
        break;
      case 5:
        run_round(round, 32, NOTIFY_N, 16);
        break;
      case 6:
        run_round(round, 63, NOTIFY_ALL, 63);
        break;
      case 7:
        run_round(round, 64, NOTIFY_N, 63);
        break;
    }
  }

  return 0;
}

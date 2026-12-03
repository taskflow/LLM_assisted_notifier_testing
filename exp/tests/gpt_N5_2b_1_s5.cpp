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

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

template <typename Pred>
void wait_or_fail(Pred&& pred, std::chrono::milliseconds timeout, const char* why) {
  const auto deadline = Clock::now() + timeout;
  unsigned spins = 0;
  while (!pred()) {
    if (Clock::now() >= deadline) {
      fail(why);
    }
    if ((++spins & 1023u) == 0u) {
      std::this_thread::sleep_for(100us);
    }
    else {
      std::this_thread::yield();
    }
  }
}

void wait_woken_exact(std::atomic<int>& woken, int expected, const char* timeout_reason) {
  const auto deadline = Clock::now() + 2500ms;
  unsigned spins = 0;

  while (true) {
    const int v = woken.load(std::memory_order_acquire);

    if (v > expected) {
      fail("more threads woke than expected");
    }

    if (v == expected) {
      return;
    }

    if (Clock::now() >= deadline) {
      fail(timeout_reason);
    }

    if ((++spins & 1023u) == 0u) {
      std::this_thread::sleep_for(100us);
    }
    else {
      std::this_thread::yield();
    }
  }
}

void run_round(int round) {
  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  const int N = 24 + 4 * (round % 5);

  tf::NonblockingNotifier notifier(static_cast<size_t>(N));

  std::atomic<int> started {0};
  std::atomic<int> woken {0};
  std::atomic<bool> go {false};

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(N));

  for (int i = 0; i < N; ++i) {
    threads.emplace_back([&, i] {
      started.fetch_add(1, std::memory_order_release);

      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(static_cast<size_t>(i));
      notifier.commit_wait(static_cast<size_t>(i));

      const int now = woken.fetch_add(1, std::memory_order_acq_rel) + 1;
      if (now > N) {
        fail("more threads woke than were created");
      }
    });
  }

  wait_or_fail(
    [&] {
      return started.load(std::memory_order_acquire) == N;
    },
    2500ms,
    "not all worker threads started"
  );

  go.store(true, std::memory_order_release);

  wait_or_fail(
    [&] {
      if (woken.load(std::memory_order_acquire) != 0) {
        fail("thread woke before any notification");
      }
      return notifier.num_waiters() == static_cast<size_t>(N);
    },
    2500ms,
    "not all threads reached committed waiter state before notification"
  );

  if (woken.load(std::memory_order_acquire) != 0) {
    fail("thread woke before notification after committed-wait barrier");
  }

  const int mode = round % 5;

  if (mode == 0) {
    notifier.notify_all();

    if (notifier.num_waiters() != 0) {
      fail("notify_all did not signal exactly all committed waiters");
    }

    wait_woken_exact(woken, N, "notify_all lost a wakeup");
  }
  else if (mode == 4) {
    for (int i = 1; i <= N; ++i) {
      notifier.notify_one();

      const size_t expected_waiters = static_cast<size_t>(N - i);
      const size_t actual_waiters = notifier.num_waiters();

      if (actual_waiters != expected_waiters) {
        fail("notify_one did not signal exactly one committed waiter");
      }
    }

    wait_woken_exact(woken, N, "notify_one sequence lost a wakeup");
  }
  else {
    int k = 1;

    if (mode == 1) {
      k = 1;
    }
    else if (mode == 2) {
      k = N / 2;
    }
    else {
      k = N - 1;
    }

    notifier.notify_n(static_cast<size_t>(k));

    const size_t expected_waiters = static_cast<size_t>(N - k);
    const size_t actual_waiters = notifier.num_waiters();

    if (actual_waiters != expected_waiters) {
      fail("notify_n did not signal exactly the requested number of committed waiters");
    }

    wait_woken_exact(woken, k, "notify_n lost a wakeup");

    notifier.notify_all();

    if (notifier.num_waiters() != 0) {
      fail("cleanup notify_all did not signal all remaining committed waiters");
    }

    wait_woken_exact(woken, N, "cleanup notify_all lost a wakeup");
  }

  for (auto& t : threads) {
    t.join();
  }
}

}  // namespace

int main() {
  const auto started = Clock::now();
  const auto stop_starting_rounds = started + 18s;

  constexpr int MAX_ROUNDS = 1000;

  for (int round = 0; round < MAX_ROUNDS; ++round) {
    if (Clock::now() >= stop_starting_rounds) {
      break;
    }
    run_round(round);
  }

  return 0;
}

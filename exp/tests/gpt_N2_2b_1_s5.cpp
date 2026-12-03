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

template <typename Pred>
void wait_until_or_fail(Clock::time_point deadline, const char* why, Pred&& pred) {
  while (!pred()) {
    if (Clock::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

}  // namespace

int main() {
  constexpr int N = 64;
  constexpr int MAX_ROUNDS = 2000;

  tf::NonblockingNotifier notifier(static_cast<size_t>(N));

  std::vector<std::atomic<int>> woke(static_cast<size_t>(MAX_ROUNDS));
  for (auto& x : woke) {
    x.store(0, std::memory_order_relaxed);
  }

  std::atomic<int> announced_round{-1};
  std::atomic<int> started{0};

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(N));

  for (int tid = 0; tid < N; ++tid) {
    threads.emplace_back([&, tid] {
      started.fetch_add(1, std::memory_order_release);

      for (int r = 0; r < MAX_ROUNDS; ++r) {
        while (announced_round.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }

        notifier.prepare_wait(static_cast<size_t>(tid));
        notifier.commit_wait(static_cast<size_t>(tid));

        int n = woke[static_cast<size_t>(r)].fetch_add(1, std::memory_order_acq_rel) + 1;
        if (n > N) {
          fail("more threads woke than exist");
        }
      }
    });
  }

  const auto test_start = Clock::now();

  wait_until_or_fail(
    test_start + std::chrono::seconds(5),
    "worker threads did not start",
    [&] {
      return started.load(std::memory_order_acquire) == N;
    }
  );

  for (int r = 0; r < MAX_ROUNDS; ++r) {
    if (Clock::now() - test_start > std::chrono::seconds(20)) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    announced_round.store(r, std::memory_order_release);

    wait_until_or_fail(
      Clock::now() + std::chrono::seconds(5),
      "threads did not reach committed waiter state",
      [&] {
        return notifier.num_waiters() == static_cast<size_t>(N);
      }
    );

    const int mode = r % 3;

    if (mode == 0) {
      notifier.notify_all();

      wait_until_or_fail(
        Clock::now() + std::chrono::seconds(5),
        "notify_all lost a wakeup",
        [&] {
          int n = woke[static_cast<size_t>(r)].load(std::memory_order_acquire);
          if (n > N) {
            fail("notify_all woke too many threads");
          }
          return n == N;
        }
      );
    }
    else {
      const int expected = 1 + ((r * 17) % (N - 1));

      if (mode == 1) {
        notifier.notify_n(static_cast<size_t>(expected));
      }
      else {
        for (int i = 0; i < expected; ++i) {
          notifier.notify_one();
        }
      }

      wait_until_or_fail(
        Clock::now() + std::chrono::seconds(5),
        mode == 1 ? "notify_n lost a wakeup" : "notify_one lost a wakeup",
        [&] {
          int n = woke[static_cast<size_t>(r)].load(std::memory_order_acquire);
          if (n > expected) {
            fail(mode == 1 ? "notify_n woke too many threads" : "notify_one woke too many threads");
          }
          return n == expected;
        }
      );

      const size_t remaining = static_cast<size_t>(N - expected);
      if (notifier.num_waiters() != remaining) {
        fail(mode == 1 ? "notify_n left the wrong number of committed waiters"
                       : "notify_one left the wrong number of committed waiters");
      }

      notifier.notify_all();

      wait_until_or_fail(
        Clock::now() + std::chrono::seconds(5),
        "notify_all failed to release remaining waiters",
        [&] {
          int n = woke[static_cast<size_t>(r)].load(std::memory_order_acquire);
          if (n > N) {
            fail("releasing remaining waiters woke too many threads");
          }
          return n == N;
        }
      );
    }

    if (woke[static_cast<size_t>(r)].load(std::memory_order_acquire) != N) {
      fail("round ended with wrong wake count");
    }

    wait_until_or_fail(
      Clock::now() + std::chrono::seconds(5),
      "notifier still has committed waiters after round",
      [&] {
        return notifier.num_waiters() == 0;
      }
    );
  }

  announced_round.store(MAX_ROUNDS, std::memory_order_release);

  for (auto& t : threads) {
    t.join();
  }

  return 0;
}

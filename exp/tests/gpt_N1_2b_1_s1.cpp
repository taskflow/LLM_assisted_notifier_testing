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

template <typename Pred>
void wait_or_fail(Pred&& pred, Clock::time_point deadline, const char* why) {
  while (!pred()) {
    if (Clock::now() >= deadline) {
      fail(why);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  size_t W = hc ? static_cast<size_t>(hc) * 2 : 16;
  if (W < 8) {
    W = 8;
  }
  if (W > 64) {
    W = 64;
  }

  constexpr int MAX_ROUNDS = 100000;
  const auto global_deadline = Clock::now() + std::chrono::seconds(20);

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> phase{0};
  std::atomic<int> woke{0};

  std::vector<std::thread> threads;
  threads.reserve(W);

  for (size_t wid = 0; wid < W; ++wid) {
    threads.emplace_back([&, wid] {
      int seen = 0;

      for (;;) {
        int p = phase.load(std::memory_order_acquire);
        while (p == seen) {
          phase.wait(p, std::memory_order_acquire);
          p = phase.load(std::memory_order_acquire);
        }

        if (p < 0) {
          return;
        }

        seen = p;

        notifier.prepare_wait(wid);
        notifier.commit_wait(wid);

        int n = woke.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (n > static_cast<int>(W)) {
          fail("more wakeups than worker threads in one round");
        }
      }
    });
  }

  auto wait_all_committed = [&] {
    const auto deadline = Clock::now() + std::chrono::seconds(3);
    wait_or_fail([&] {
      if (woke.load(std::memory_order_acquire) != 0) {
        fail("a thread woke before any notification");
      }
      return notifier.num_waiters() == W;
    }, deadline, "timeout waiting for all threads to enter committed waiter state");

    if (woke.load(std::memory_order_acquire) != 0) {
      fail("a thread woke before notification after all waiters committed");
    }
  };

  auto wait_woke_exact = [&](int expected, const char* timeout_why) {
    const auto deadline = Clock::now() + std::chrono::seconds(3);
    wait_or_fail([&] {
      int v = woke.load(std::memory_order_acquire);
      if (v > expected) {
        fail("more threads woke than expected");
      }
      return v >= expected;
    }, deadline, timeout_why);

    if (woke.load(std::memory_order_acquire) != expected) {
      fail("wrong number of threads woke");
    }
  };

  auto wait_waiters_exact = [&](size_t expected, const char* timeout_why) {
    const auto deadline = Clock::now() + std::chrono::seconds(3);
    wait_or_fail([&] {
      return notifier.num_waiters() == expected;
    }, deadline, timeout_why);
  };

  for (int round = 1; round <= MAX_ROUNDS; ++round) {
    if (Clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    woke.store(0, std::memory_order_release);

    phase.store(round, std::memory_order_release);
    phase.notify_all();

    wait_all_committed();

    const int mode = round % 3;

    if (mode == 0) {
      notifier.notify_all();

      wait_woke_exact(static_cast<int>(W), "timeout waiting for notify_all to wake all threads");
      wait_waiters_exact(0, "wrong committed waiter count after notify_all");
    }
    else if (mode == 1) {
      for (size_t i = 1; i <= W; ++i) {
        notifier.notify_one();

        wait_woke_exact(static_cast<int>(i), "timeout waiting for notify_one to wake one thread");
        wait_waiters_exact(W - i, "wrong committed waiter count after notify_one");
      }
    }
    else {
      const size_t first = 1 + (static_cast<size_t>(round) * 7) % (W - 1);
      const size_t second = W - first;

      notifier.notify_n(first);

      wait_woke_exact(static_cast<int>(first), "timeout waiting for notify_n first batch");
      wait_waiters_exact(second, "wrong committed waiter count after notify_n first batch");

      notifier.notify_n(second);

      wait_woke_exact(static_cast<int>(W), "timeout waiting for notify_n second batch");
      wait_waiters_exact(0, "wrong committed waiter count after notify_n second batch");
    }
  }

  phase.store(-1, std::memory_order_release);
  phase.notify_all();

  for (auto& t : threads) {
    t.join();
  }

  return 0;
}

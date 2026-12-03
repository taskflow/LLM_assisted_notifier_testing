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
bool wait_until(Pred&& pred, Clock::time_point deadline) {
  while (!pred()) {
    if (Clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  return true;
}

}  // namespace

int main() {
  constexpr int N = 8;
  constexpr int ROUNDS = 1000;

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> current_round{-1};
  std::atomic<int> woke{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for (int tid = 0; tid < N; ++tid) {
    threads.emplace_back([&, tid] {
      for (int r = 0; r < ROUNDS; ++r) {
        for (;;) {
          int cr = current_round.load(std::memory_order_acquire);
          if (cr == r) {
            break;
          }
          if (cr > r) {
            fail("worker observed skipped round");
          }
          if (stop.load(std::memory_order_acquire)) {
            return;
          }
          current_round.wait(cr, std::memory_order_relaxed);
        }

        notifier.prepare_wait(static_cast<size_t>(tid));
        notifier.commit_wait(static_cast<size_t>(tid));

        int after = woke.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (after > N) {
          fail("more wakeups than waiter threads");
        }
      }
    });
  }

  for (int r = 0; r < ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    if (notifier.num_waiters() != 0) {
      fail("waiters left over before starting round");
    }

    woke.store(0, std::memory_order_release);
    current_round.store(r, std::memory_order_release);
    current_round.notify_all();

    if (!wait_until([&] {
          if (woke.load(std::memory_order_acquire) != 0) {
            fail("thread woke before notification");
          }
          return notifier.num_waiters() == static_cast<size_t>(N);
        }, Clock::now() + std::chrono::seconds(3))) {
      fail("timeout waiting for all threads to enter committed waiter state");
    }

    if (woke.load(std::memory_order_acquire) != 0) {
      fail("thread woke before notification after all waiters committed");
    }

    int expected = 0;

    switch (r % 6) {
      case 0:
        expected = 1;
        notifier.notify_one();
        break;
      case 1:
        expected = 2;
        notifier.notify_n(static_cast<size_t>(expected));
        break;
      case 2:
        expected = N / 2;
        notifier.notify_n(static_cast<size_t>(expected));
        break;
      case 3:
        expected = N - 1;
        notifier.notify_n(static_cast<size_t>(expected));
        break;
      case 4:
        expected = 3;
        for (int i = 0; i < expected; ++i) {
          notifier.notify_one();
        }
        break;
      case 5:
        expected = N;
        notifier.notify_all();
        break;
    }

    const size_t expected_remaining = static_cast<size_t>(N - expected);
    if (notifier.num_waiters() != expected_remaining) {
      fail("wrong number of committed waiters after notification");
    }

    if (!wait_until([&] {
          int n = woke.load(std::memory_order_acquire);
          if (n > expected) {
            fail("too many threads woke after notification");
          }
          return n == expected;
        }, Clock::now() + std::chrono::seconds(3))) {
      fail("timeout waiting for exactly the expected wakeups");
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (woke.load(std::memory_order_acquire) != expected) {
      fail("wake count changed past the expected number");
    }

    if (expected < N) {
      notifier.notify_all();

      if (notifier.num_waiters() != 0) {
        fail("cleanup notify_all did not signal all remaining waiters");
      }

      if (!wait_until([&] {
            int n = woke.load(std::memory_order_acquire);
            if (n > N) {
              fail("too many total wakeups after cleanup");
            }
            return n == N;
          }, Clock::now() + std::chrono::seconds(3))) {
        fail("timeout waiting for cleanup wakeups");
      }
    }

    if (woke.load(std::memory_order_acquire) != N) {
      fail("round ended with wrong total wake count");
    }

    if (notifier.num_waiters() != 0) {
      fail("round ended with committed waiters still present");
    }
  }

  stop.store(true, std::memory_order_release);
  current_round.notify_all();

  for (auto& t : threads) {
    t.join();
  }

  return 0;
}

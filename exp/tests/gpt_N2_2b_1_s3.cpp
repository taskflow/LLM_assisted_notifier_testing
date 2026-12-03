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

template <typename Predicate>
void wait_until_or_fail(Predicate&& pred,
                        const char* why,
                        std::chrono::steady_clock::time_point deadline) {
  unsigned spins = 0;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      fail(why);
    }

    if ((++spins & 0xffu) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
}

}  // namespace

int main() {
  constexpr std::size_t N = 32;
  constexpr int MAX_ROUNDS = 20000;

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> generation{0};
  std::atomic<int> woke{0};
  std::atomic<int> finished{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for (std::size_t i = 0; i < N; ++i) {
    threads.emplace_back([&, i] {
      int seen = 0;

      for (;;) {
        int g = generation.load(std::memory_order_acquire);

        while (g == seen) {
          if (stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
          g = generation.load(std::memory_order_acquire);
        }

        if (stop.load(std::memory_order_acquire)) {
          return;
        }

        notifier.prepare_wait(i);
        notifier.commit_wait(i);

        woke.fetch_add(1, std::memory_order_acq_rel);
        finished.fetch_add(1, std::memory_order_acq_rel);

        seen = g;
      }
    });
  }

  const auto test_start = std::chrono::steady_clock::now();
  const auto last_round_start = test_start + std::chrono::seconds(20);
  const auto hard_deadline = test_start + std::chrono::seconds(24);

  for (int round = 1;
       round <= MAX_ROUNDS && std::chrono::steady_clock::now() < last_round_start;
       ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    woke.store(0, std::memory_order_release);
    finished.store(0, std::memory_order_release);

    generation.store(round, std::memory_order_release);

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    if (deadline > hard_deadline) {
      deadline = hard_deadline;
    }

    wait_until_or_fail(
      [&] {
        if (woke.load(std::memory_order_acquire) != 0) {
          fail("thread woke before notification");
        }
        return notifier.num_waiters() == N;
      },
      "timeout waiting for all threads to reach committed waiter state",
      deadline
    );

    if (woke.load(std::memory_order_acquire) != 0) {
      fail("thread woke before notification");
    }

    if (notifier.num_waiters() != N) {
      fail("not all threads were committed waiters before notification");
    }

    // Exactly one notification operation is performed per round, and it is
    // performed only after all worker threads are committed waiters.
    if ((round & 1) == 0) {
      notifier.notify_all();
    }
    else {
      notifier.notify_n(N);
    }

    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    if (deadline > hard_deadline) {
      deadline = hard_deadline;
    }

    wait_until_or_fail(
      [&] {
        const int w = woke.load(std::memory_order_acquire);
        if (w > static_cast<int>(N)) {
          fail("too many threads woke");
        }
        return finished.load(std::memory_order_acquire) == static_cast<int>(N);
      },
      "timeout after notification; probable lost wakeup",
      deadline
    );

    if (woke.load(std::memory_order_acquire) != static_cast<int>(N)) {
      fail("wrong number of threads woke");
    }

    if (finished.load(std::memory_order_acquire) != static_cast<int>(N)) {
      fail("wrong number of threads finished");
    }

    if (notifier.num_waiters() != 0) {
      fail("waiters remained after all threads reported wakeup");
    }
  }

  stop.store(true, std::memory_order_release);
  generation.fetch_add(1, std::memory_order_acq_rel);

  for (auto& t : threads) {
    t.join();
  }

  if (notifier.num_waiters() != 0) {
    fail("waiters remained at test shutdown");
  }

  return 0;
}

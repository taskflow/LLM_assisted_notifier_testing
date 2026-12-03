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

using namespace std::chrono_literals;

template <typename Pred>
void wait_until_or_fail(Pred&& pred, const char* why) {
  const auto deadline = std::chrono::steady_clock::now() + 4s;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

void wait_woke_exact_or_fail(std::atomic<size_t>& woke, size_t expected, const char* why) {
  const auto deadline = std::chrono::steady_clock::now() + 4s;
  while (true) {
    size_t v = woke.load(std::memory_order_seq_cst);
    if (v == expected) {
      return;
    }
    if (v > expected) {
      fail("too many threads woke");
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

int main() {
  constexpr size_t N = 32;
  constexpr size_t ROUNDS = 1000;

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> phase {0};
  std::atomic<int> released {0};
  std::atomic<size_t> woke {0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for (size_t id = 0; id < N; ++id) {
    threads.emplace_back([&, id] {
      for (size_t round = 1; round <= ROUNDS; ++round) {
        while (phase.load(std::memory_order_seq_cst) < static_cast<int>(round)) {
          std::this_thread::yield();
        }

        if (phase.load(std::memory_order_seq_cst) != static_cast<int>(round)) {
          fail("worker missed a round");
        }

        // Use the documented two-phase protocol.  The main thread deliberately
        // waits until all workers have reached the committed waiter state before
        // setting this predicate and notifying.
        if (released.load(std::memory_order_seq_cst) >= static_cast<int>(round)) {
          woke.fetch_add(1, std::memory_order_seq_cst);
          continue;
        }

        notifier.prepare_wait(id);

        if (released.load(std::memory_order_seq_cst) >= static_cast<int>(round)) {
          notifier.cancel_wait(id);
          woke.fetch_add(1, std::memory_order_seq_cst);
          continue;
        }

        notifier.commit_wait(id);
        woke.fetch_add(1, std::memory_order_seq_cst);
      }
    });
  }

  for (size_t round = 1; round <= ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %zu\n", round);
    std::fflush(stderr);

    woke.store(0, std::memory_order_seq_cst);
    phase.store(static_cast<int>(round), std::memory_order_seq_cst);

    wait_until_or_fail([&] {
      return notifier.num_waiters() == N;
    }, "timeout waiting for all threads to become committed waiters");

    if (woke.load(std::memory_order_seq_cst) != 0) {
      fail("thread woke before notification");
    }

    released.store(static_cast<int>(round), std::memory_order_seq_cst);

    switch (round % 4) {
      case 0: {
        notifier.notify_all();

        wait_woke_exact_or_fail(
          woke, N, "timeout waiting for notify_all to wake all waiters"
        );

        if (notifier.num_waiters() != 0) {
          fail("notify_all left committed waiters behind");
        }
      } break;

      case 1: {
        for (size_t i = 1; i <= N; ++i) {
          notifier.notify_one();

          wait_woke_exact_or_fail(
            woke, i, "timeout waiting for notify_one to wake one waiter"
          );

          if (notifier.num_waiters() != N - i) {
            fail("notify_one woke an unexpected number of waiters");
          }
        }
      } break;

      case 2: {
        constexpr size_t EXPECTED = N / 2;

        notifier.notify_n(EXPECTED);

        wait_woke_exact_or_fail(
          woke, EXPECTED, "timeout waiting for notify_n(N/2) waiters"
        );

        if (notifier.num_waiters() != N - EXPECTED) {
          fail("notify_n(N/2) woke an unexpected number of waiters");
        }

        notifier.notify_all();

        wait_woke_exact_or_fail(
          woke, N, "timeout waiting for cleanup notify_all after notify_n(N/2)"
        );

        if (notifier.num_waiters() != 0) {
          fail("cleanup notify_all after notify_n(N/2) left waiters behind");
        }
      } break;

      case 3: {
        constexpr size_t EXPECTED = N - 1;

        notifier.notify_n(EXPECTED);

        wait_woke_exact_or_fail(
          woke, EXPECTED, "timeout waiting for notify_n(N-1) waiters"
        );

        if (notifier.num_waiters() != N - EXPECTED) {
          fail("notify_n(N-1) woke an unexpected number of waiters");
        }

        notifier.notify_all();

        wait_woke_exact_or_fail(
          woke, N, "timeout waiting for cleanup notify_all after notify_n(N-1)"
        );

        if (notifier.num_waiters() != 0) {
          fail("cleanup notify_all after notify_n(N-1) left waiters behind");
        }
      } break;
    }
  }

  for (auto& t : threads) {
    t.join();
  }

  return 0;
}

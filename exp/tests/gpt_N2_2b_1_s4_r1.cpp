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

// The earlier test waited until every worker was a fully parked committed
// waiter before notifying.  That turns the notifier into a stable-state stack
// test and avoids the important race window: notifications racing with
// waiters that are in the pre-wait/commit transition.  This test deliberately
// lines all workers up after prepare_wait and after the required predicate
// re-check, then releases workers and notifier threads nearly simultaneously.

template <typename Pred>
void wait_until_or_fail(Pred&& pred, const char* why) {
  const auto deadline = std::chrono::steady_clock::now() + 3s;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

void wait_woke_exact_or_fail(
  std::atomic<size_t>& woke,
  size_t expected,
  const char* why
) {
  const auto deadline = std::chrono::steady_clock::now() + 3s;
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
  constexpr size_t N = 64;
  constexpr size_t NOTIFIERS = 8;
  constexpr size_t ROUNDS = 4000;

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> phase {0};
  std::atomic<int> released {0};

  // Separate gates let us start waiters and notifiers in either order.
  std::atomic<int> worker_go {0};
  std::atomic<int> notify_go {0};

  std::atomic<size_t> at_gate {0};
  std::atomic<size_t> woke {0};

  // Notifier-job control.
  // kind 0: every notifier thread calls notify_all
  // kind 1: job_count total notify_one calls, distributed among notifier threads
  // kind 2: job_count total notify_n chunks, summing to job_total_wake
  std::atomic<int> job_kind {0};
  std::atomic<size_t> job_count {0};
  std::atomic<size_t> job_total_wake {0};
  std::atomic<size_t> job_next {0};
  std::atomic<size_t> notifier_done {0};
  std::atomic<bool> stop_notifiers {false};

  std::vector<std::thread> notifier_threads;
  notifier_threads.reserve(NOTIFIERS);

  for (size_t tid = 0; tid < NOTIFIERS; ++tid) {
    notifier_threads.emplace_back([&, tid] {
      int last = 0;

      while (true) {
        int r;
        while ((r = notify_go.load(std::memory_order_seq_cst)) == last) {
          if (stop_notifiers.load(std::memory_order_seq_cst)) {
            return;
          }
          std::this_thread::yield();
        }

        if (stop_notifiers.load(std::memory_order_seq_cst)) {
          return;
        }

        last = r;

        int kind = job_kind.load(std::memory_order_seq_cst);

        if (kind == 0) {
          notifier.notify_all();
        }
        else if (kind == 1) {
          while (true) {
            size_t idx = job_next.fetch_add(1, std::memory_order_seq_cst);
            if (idx >= job_count.load(std::memory_order_seq_cst)) {
              break;
            }
            notifier.notify_one();
          }
        }
        else if (kind == 2) {
          const size_t chunks = job_count.load(std::memory_order_seq_cst);
          const size_t total  = job_total_wake.load(std::memory_order_seq_cst);

          while (true) {
            size_t idx = job_next.fetch_add(1, std::memory_order_seq_cst);
            if (idx >= chunks) {
              break;
            }

            size_t base = total / chunks;
            size_t rem  = total % chunks;
            size_t n    = base + (idx < rem ? 1 : 0);

            if (n != 0) {
              notifier.notify_n(n);
            }
          }
        }
        else {
          fail("invalid notifier job kind");
        }

        notifier_done.fetch_add(1, std::memory_order_seq_cst);
      }
    });
  }

  std::vector<std::thread> workers;
  workers.reserve(N);

  for (size_t id = 0; id < N; ++id) {
    workers.emplace_back([&, id] {
      for (size_t round = 1; round <= ROUNDS; ++round) {
        while (phase.load(std::memory_order_seq_cst) < static_cast<int>(round)) {
          std::this_thread::yield();
        }

        if (phase.load(std::memory_order_seq_cst) != static_cast<int>(round)) {
          fail("worker missed a round");
        }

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

        // All workers stop here after the required predicate re-check but
        // before commit_wait.  The main thread will set the predicate and race
        // notifications against these commit_wait calls.
        at_gate.fetch_add(1, std::memory_order_seq_cst);

        while (worker_go.load(std::memory_order_seq_cst) < static_cast<int>(round)) {
          std::this_thread::yield();
        }

        // Spread the commit attempts so each round tends to contain a mixture
        // of pre-waiters, committing waiters, and already parked waiters.
        unsigned delay = static_cast<unsigned>((id * 17 + round * 13) & 127u);
        for (unsigned k = 0; k < delay; ++k) {
          if ((k & 7u) == 0u) {
            std::this_thread::yield();
          }
          else {
            std::atomic_signal_fence(std::memory_order_seq_cst);
          }
        }

        notifier.commit_wait(id);
        woke.fetch_add(1, std::memory_order_seq_cst);
      }
    });
  }

  for (size_t round = 1; round <= ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %zu\n", round);
    std::fflush(stderr);

    at_gate.store(0, std::memory_order_seq_cst);
    woke.store(0, std::memory_order_seq_cst);

    job_next.store(0, std::memory_order_seq_cst);
    notifier_done.store(0, std::memory_order_seq_cst);

    const int pattern = static_cast<int>(round % 4);

    size_t expected_after_first_notify = N;

    if (pattern == 0) {
      job_kind.store(0, std::memory_order_seq_cst);       // concurrent notify_all
      job_count.store(0, std::memory_order_seq_cst);
      job_total_wake.store(N, std::memory_order_seq_cst);
      expected_after_first_notify = N;
    }
    else if (pattern == 1) {
      job_kind.store(1, std::memory_order_seq_cst);       // N concurrent notify_one calls
      job_count.store(N, std::memory_order_seq_cst);
      job_total_wake.store(N, std::memory_order_seq_cst);
      expected_after_first_notify = N;
    }
    else if (pattern == 2) {
      job_kind.store(2, std::memory_order_seq_cst);       // notify_n chunks totaling N/2
      job_count.store(NOTIFIERS, std::memory_order_seq_cst);
      job_total_wake.store(N / 2, std::memory_order_seq_cst);
      expected_after_first_notify = N / 2;
    }
    else {
      job_kind.store(2, std::memory_order_seq_cst);       // notify_n chunks totaling N-1
      job_count.store(NOTIFIERS, std::memory_order_seq_cst);
      job_total_wake.store(N - 1, std::memory_order_seq_cst);
      expected_after_first_notify = N - 1;
    }

    phase.store(static_cast<int>(round), std::memory_order_seq_cst);

    wait_until_or_fail([&] {
      return at_gate.load(std::memory_order_seq_cst) == N;
    }, "timeout waiting for all workers to reach pre-commit gate");

    if (notifier.num_waiters() != 0) {
      fail("worker committed before the commit gate opened");
    }

    released.store(static_cast<int>(round), std::memory_order_seq_cst);

    // Alternate the ordering.  Some rounds notify while all workers are still
    // pre-waiters; most rounds let workers start committing first and then race
    // the notifiers into the transition window.
    if ((round & 7u) == 0u) {
      notify_go.store(static_cast<int>(round), std::memory_order_seq_cst);
      std::this_thread::yield();
      worker_go.store(static_cast<int>(round), std::memory_order_seq_cst);
    }
    else {
      worker_go.store(static_cast<int>(round), std::memory_order_seq_cst);

      for (size_t k = 0; k < (round & 3u); ++k) {
        std::this_thread::yield();
      }

      notify_go.store(static_cast<int>(round), std::memory_order_seq_cst);
    }

    wait_until_or_fail([&] {
      return notifier_done.load(std::memory_order_seq_cst) == NOTIFIERS;
    }, "timeout waiting for notifier threads to finish first notification wave");

    if (expected_after_first_notify == N) {
      wait_woke_exact_or_fail(
        woke, N, "timeout waiting for first notification wave to wake all workers"
      );

      wait_until_or_fail([&] {
        return notifier.num_waiters() == 0;
      }, "first notification wave left committed waiters behind");
    }
    else {
      wait_woke_exact_or_fail(
        woke,
        expected_after_first_notify,
        "timeout waiting for partial notification wave"
      );

      // The remaining workers are intentionally still allowed to be asleep.
      // Wake them with a cleanup notify_all before advancing to the next round.
      notifier.notify_all();

      wait_woke_exact_or_fail(
        woke, N, "timeout waiting for cleanup notify_all after partial wave"
      );

      wait_until_or_fail([&] {
        return notifier.num_waiters() == 0;
      }, "cleanup notify_all left committed waiters behind");
    }
  }

  for (auto& t : workers) {
    t.join();
  }

  stop_notifiers.store(true, std::memory_order_seq_cst);
  notify_go.store(static_cast<int>(ROUNDS + 1), std::memory_order_seq_cst);

  for (auto& t : notifier_threads) {
    t.join();
  }

  return 0;
}

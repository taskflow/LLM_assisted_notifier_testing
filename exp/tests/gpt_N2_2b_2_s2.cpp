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

void short_race_delay(int r) {
  switch (r & 7) {
    case 0:
      break;
    case 1:
      std::this_thread::yield();
      break;
    case 2:
      for (int i = 0; i < 8; ++i) {
        std::this_thread::yield();
      }
      break;
    case 3:
      std::this_thread::sleep_for(std::chrono::microseconds(1));
      break;
    case 4:
      std::this_thread::sleep_for(std::chrono::microseconds(10));
      break;
    case 5:
      for (int i = 0; i < 200; ++i) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
      break;
    case 6:
      for (int i = 0; i < 1000; ++i) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
      break;
    default:
      std::this_thread::sleep_for(std::chrono::microseconds(50));
      break;
  }
}

bool wait_until_at_least(
  std::atomic<int>& counter,
  int target,
  std::chrono::steady_clock::time_point deadline
) {
  int spins = 0;
  while (counter.load(std::memory_order_acquire) < target) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    if ((++spins & 255) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

}  // namespace

int main() {
  using clock = std::chrono::steady_clock;

  unsigned hc = std::thread::hardware_concurrency();
  std::size_t N = hc ? static_cast<std::size_t>(hc) * 2u : 16u;
  if (N < 8u) {
    N = 8u;
  }
  if (N > 32u) {
    N = 32u;
  }

  constexpr int MAX_ROUNDS = 50000;

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> current_round{0};
  std::atomic<int> predicate{0};
  std::atomic<int> prepared{0};
  std::atomic<int> completed{0};
  std::atomic<int> gate{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> waiters;
  waiters.reserve(N);

  for (std::size_t wid = 0; wid < N; ++wid) {
    waiters.emplace_back([&, wid] {
      int expected_round = 1;

      for (;;) {
        while (
          current_round.load(std::memory_order_acquire) < expected_round &&
          !stop.load(std::memory_order_acquire)
        ) {
          std::this_thread::yield();
        }

        if (stop.load(std::memory_order_acquire)) {
          return;
        }

        notifier.prepare_wait(wid);

        if (predicate.load(std::memory_order_seq_cst) != 0) {
          notifier.cancel_wait(wid);
          completed.fetch_add(1, std::memory_order_acq_rel);
          ++expected_round;
          continue;
        }

        prepared.fetch_add(1, std::memory_order_acq_rel);

        while (
          gate.load(std::memory_order_acquire) == 0 &&
          !stop.load(std::memory_order_acquire)
        ) {
          std::this_thread::yield();
        }

        if (stop.load(std::memory_order_acquire)) {
          return;
        }

        notifier.commit_wait(wid);

        if (predicate.load(std::memory_order_seq_cst) == 0) {
          fail("commit_wait returned before the predicate was made true");
        }

        completed.fetch_add(1, std::memory_order_acq_rel);
        ++expected_round;
      }
    });
  }

  const auto started = clock::now();
  const auto stop_starting_rounds_at = started + std::chrono::seconds(20);

  int last_round = 0;

  for (int round = 1; round <= MAX_ROUNDS; ++round) {
    if (clock::now() >= stop_starting_rounds_at) {
      break;
    }

    last_round = round;
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    predicate.store(0, std::memory_order_seq_cst);
    prepared.store(0, std::memory_order_release);
    completed.store(0, std::memory_order_release);
    gate.store(0, std::memory_order_release);

    current_round.store(round, std::memory_order_release);

    auto deadline = clock::now() + std::chrono::seconds(4);

    if (!wait_until_at_least(prepared, static_cast<int>(N), deadline)) {
      fail("not all waiters reached the prepared pre-wait stage");
    }

    switch (round % 5) {
      case 0:
        // All waiters are deliberately held in the pre-wait window.
        // notify_all must advance the epoch for every pre-waiter.
        predicate.store(1, std::memory_order_seq_cst);
        notifier.notify_all();
        gate.store(1, std::memory_order_release);
        break;

      case 1:
        // Same pre-wait window, but consume it with repeated notify_one calls.
        // This stresses ordered pre-waiter ticket/epoch handling.
        predicate.store(1, std::memory_order_seq_cst);
        for (std::size_t i = 0; i < N; ++i) {
          notifier.notify_one();
        }
        gate.store(1, std::memory_order_release);
        break;

      case 2: {
        // Split notify_n calls so the first call only partially advances the
        // pre-waiter set and the second must finish the remainder.
        predicate.store(1, std::memory_order_seq_cst);
        std::size_t first = N / 2;
        std::size_t second = N - first;
        notifier.notify_n(first);
        notifier.notify_n(second);
        gate.store(1, std::memory_order_release);
        break;
      }

      case 3:
        // Release waiters while the predicate is still false.  They race from
        // pre-wait through commit_wait into _park while notify_all races them.
        gate.store(1, std::memory_order_release);
        short_race_delay(round);
        predicate.store(1, std::memory_order_seq_cst);
        notifier.notify_all();
        break;

      default:
        // Same commit/_park race, but wake with notify_one repeatedly.
        gate.store(1, std::memory_order_release);
        short_race_delay(round);
        predicate.store(1, std::memory_order_seq_cst);
        for (std::size_t i = 0; i < N; ++i) {
          notifier.notify_one();
        }
        break;
    }

    deadline = clock::now() + std::chrono::seconds(4);

    if (!wait_until_at_least(completed, static_cast<int>(N), deadline)) {
      if (predicate.load(std::memory_order_seq_cst) != 0 && notifier.num_waiters() != 0) {
        fail("lost wakeup: predicate is true but at least one waiter remains parked");
      }
      fail("not all waiters completed after notification");
    }
  }

  stop.store(true, std::memory_order_release);
  current_round.store(last_round + 1000000, std::memory_order_release);

  for (auto& t : waiters) {
    t.join();
  }

  return 0;
}

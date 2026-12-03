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

    if ((++spins & 4095u) == 0u) {
      std::this_thread::sleep_for(100us);
    }
    else {
      std::this_thread::yield();
    }
  }
}

size_t choose_threshold(size_t n, int round) {
  if (n <= 2) {
    return 1;
  }

  switch (round % 12) {
    case 0:  return 1;
    case 1:  return 2 < n ? 2 : 1;
    case 2:  return 4 < n ? 4 : n - 1;
    case 3:  return 8 < n ? 8 : n - 1;
    case 4:  return n / 8 ? n / 8 : 1;
    case 5:  return n / 4 ? n / 4 : 1;
    case 6:  return n / 3 ? n / 3 : 1;
    case 7:  return n / 2 ? n / 2 : 1;
    case 8:  return (3 * n) / 4 < n ? (3 * n) / 4 : n - 1;
    case 9:  return n - 1;
    default: {
      size_t x = 1 + (static_cast<size_t>(round) * 37u) % (n - 1);
      return x == 0 ? 1 : x;
    }
  }
}

}  // namespace

int main() {
  const auto started = Clock::now();
  const auto stop_starting_rounds = started + 18s;

  unsigned hc = std::thread::hardware_concurrency();
  size_t N = hc ? static_cast<size_t>(hc) * 16u : 256u;

  if (N < 128u) {
    N = 128u;
  }
  if (N > 256u) {
    N = 256u;
  }

  constexpr int MAX_ROUNDS = 5000;

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> round {-1};
  std::atomic<int> release_round {-1};
  std::atomic<int> notify_round {-1};
  std::atomic<int> notified_round {-1};

  std::atomic<int> prepared {0};
  std::atomic<int> woken {0};

  std::atomic<size_t> target_waiters {1};
  std::atomic<bool> stop {false};
  std::atomic<bool> race_active {false};

  std::vector<std::thread> workers;
  workers.reserve(N);

  for (size_t i = 0; i < N; ++i) {
    workers.emplace_back([&, i] {
      for (int r = 0; r < MAX_ROUNDS; ++r) {
        unsigned spins = 0;

        while (round.load(std::memory_order_acquire) != r) {
          if (stop.load(std::memory_order_acquire)) {
            return;
          }

          if ((++spins & 4095u) == 0u) {
            std::this_thread::sleep_for(50us);
          }
          else {
            std::this_thread::yield();
          }
        }

        notifier.prepare_wait(i);

        const int p = prepared.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (p > static_cast<int>(N)) {
          fail("more workers prepared than expected");
        }

        spins = 0;
        while (release_round.load(std::memory_order_acquire) != r) {
          if ((++spins & 4095u) == 0u) {
            std::this_thread::sleep_for(50us);
          }
          else {
            std::this_thread::yield();
          }
        }

        notifier.commit_wait(i);

        const int w = woken.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (w > static_cast<int>(N)) {
          fail("more workers woke than expected");
        }
      }
    });
  }

  std::thread racer([&] {
    int last = -1;

    while (!stop.load(std::memory_order_acquire)) {
      const int r = notify_round.load(std::memory_order_acquire);

      if (r == last) {
        std::this_thread::yield();
        continue;
      }

      last = r;

      if (stop.load(std::memory_order_acquire)) {
        break;
      }

      const size_t target = target_waiters.load(std::memory_order_acquire);
      unsigned spins = 0;

      while (!stop.load(std::memory_order_acquire) && notifier.num_waiters() < target) {
        if ((++spins & 8191u) == 0u) {
          std::this_thread::yield();
        }
      }

      if (stop.load(std::memory_order_acquire)) {
        break;
      }

      notifier.notify_all();
      notified_round.store(r, std::memory_order_release);
    }
  });

  std::vector<std::thread> scanners;

  unsigned scanner_count = hc ? hc / 2u : 2u;
  if (scanner_count < 2u) {
    scanner_count = 2u;
  }
  if (scanner_count > 8u) {
    scanner_count = 8u;
  }

  scanners.reserve(scanner_count);

  for (unsigned s = 0; s < scanner_count; ++s) {
    scanners.emplace_back([&] {
      size_t sink = 0;

      while (!stop.load(std::memory_order_acquire)) {
        if (race_active.load(std::memory_order_acquire)) {
          sink += notifier.num_waiters();
          std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        else {
          std::this_thread::yield();
        }
      }

      if (sink == static_cast<size_t>(-1)) {
        fail("impossible scanner value");
      }
    });
  }

  int completed_rounds = 0;

  for (int r = 0; r < MAX_ROUNDS; ++r) {
    if (Clock::now() >= stop_starting_rounds) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_release);
    woken.store(0, std::memory_order_release);
    notified_round.store(-1, std::memory_order_release);
    race_active.store(false, std::memory_order_release);

    const size_t threshold = choose_threshold(N, r);
    target_waiters.store(threshold, std::memory_order_release);

    round.store(r, std::memory_order_release);

    wait_or_fail(
      [&] {
        return prepared.load(std::memory_order_acquire) == static_cast<int>(N);
      },
      5s,
      "not all workers reached the prepared pre-wait state"
    );

    if (woken.load(std::memory_order_acquire) != 0) {
      fail("worker woke before notification");
    }

    race_active.store(true, std::memory_order_release);
    release_round.store(r, std::memory_order_release);
    notify_round.store(r, std::memory_order_release);

    wait_or_fail(
      [&] {
        return notified_round.load(std::memory_order_acquire) == r;
      },
      5s,
      "racing notifier did not observe the partial waiter state"
    );

    wait_or_fail(
      [&] {
        const int v = woken.load(std::memory_order_acquire);

        if (v > static_cast<int>(N)) {
          fail("more workers woke than were created");
        }

        return v == static_cast<int>(N);
      },
      5s,
      "notify_all lost a wakeup while racing commit_wait"
    );

    race_active.store(false, std::memory_order_release);

    if (notifier.num_waiters() != 0) {
      fail("waiters remain after all workers reported wakeup");
    }

    ++completed_rounds;
  }

  stop.store(true, std::memory_order_release);
  race_active.store(false, std::memory_order_release);
  round.store(MAX_ROUNDS + 1, std::memory_order_release);
  release_round.store(MAX_ROUNDS + 1, std::memory_order_release);
  notify_round.store(MAX_ROUNDS + 1, std::memory_order_release);

  for (auto& t : workers) {
    t.join();
  }

  racer.join();

  for (auto& t : scanners) {
    t.join();
  }

  if (completed_rounds == 0) {
    fail("no rounds completed");
  }

  return 0;
}

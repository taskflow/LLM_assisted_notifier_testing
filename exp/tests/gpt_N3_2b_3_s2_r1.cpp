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

template <typename Pred>
bool spin_until(Pred&& pred, std::chrono::steady_clock::time_point deadline) {
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

unsigned mix(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

void jitter(unsigned n) {
  for (unsigned i = 0; i < n; ++i) {
    if ((i & 15u) == 0u) {
      std::this_thread::yield();
    }
    else {
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }
  }
}

}  // namespace

int main() {
  using namespace std::chrono;

  // The earlier test over-constrained the schedule: it waited until the
  // waiter had prepared, ran notify_one to completion, and only then allowed
  // commit_wait to execute.  That validates only the non-racy prewait fast
  // path.  This test publishes many prewaiters, then lets commit_wait and
  // notify_one race against each other with varied small delays.
  constexpr int WAITERS = 32;
  constexpr int ROUNDS = 100000;

  const auto test_start = steady_clock::now();

  // Leave enough room for the bounded waits inside the last round.
  const auto latest_round_start = test_start + seconds(10);

  for (int round = 0; round < ROUNDS; ++round) {
    if (steady_clock::now() >= latest_round_start) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(WAITERS);

    std::atomic<int> prepared{0};
    std::atomic<int> notify_ready{0};
    std::atomic<int> entering_commit{0};
    std::atomic<int> notifications_done{0};
    std::atomic<int> done{0};

    std::atomic<bool> start_commit{false};
    std::atomic<bool> start_notify{false};

    std::vector<std::thread> waiters;
    std::vector<std::thread> notifiers;
    waiters.reserve(WAITERS);
    notifiers.reserve(WAITERS);

    for (int wid = 0; wid < WAITERS; ++wid) {
      waiters.emplace_back([&, wid, round] {
        notifier.prepare_wait(static_cast<size_t>(wid));

        prepared.fetch_add(1, std::memory_order_release);

        while (!start_commit.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        // Keep a mixture of waiters: some enter commit_wait immediately while
        // others remain in the pre-wait window briefly.  This makes notify_one
        // race with both pre-wait and commit paths instead of observing a
        // fully serialized state.
        unsigned d = mix(static_cast<unsigned>(round * 1315423911u + wid * 2654435761u));
        if ((wid & 3) != 0) {
          jitter(d & 0x1ffu);
        }

        entering_commit.fetch_add(1, std::memory_order_release);
        notifier.commit_wait(static_cast<size_t>(wid));
        done.fetch_add(1, std::memory_order_release);
      });
    }

    for (int i = 0; i < WAITERS; ++i) {
      notifiers.emplace_back([&, i, round] {
        notify_ready.fetch_add(1, std::memory_order_release);

        while (!start_notify.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        unsigned d = mix(static_cast<unsigned>(round * 2246822519u + i * 3266489917u));
        jitter(d & 0xffu);

        notifier.notify_one();
        notifications_done.fetch_add(1, std::memory_order_release);
      });
    }

    if (!spin_until(
          [&] {
            return prepared.load(std::memory_order_acquire) == WAITERS &&
                   notify_ready.load(std::memory_order_acquire) == WAITERS;
          },
          steady_clock::now() + seconds(4))) {
      fail("threads did not reach the pre-race barrier");
    }

    start_commit.store(true, std::memory_order_release);

    // Try to start notifications while some threads are already inside
    // commit_wait and others are still in the prepare/commit window.  This is
    // deliberately a soft synchronization point: if the scheduler does not
    // produce the ideal overlap quickly, proceed anyway rather than hanging.
    spin_until(
      [&] {
        return entering_commit.load(std::memory_order_acquire) >= WAITERS / 4;
      },
      steady_clock::now() + seconds(1));

    start_notify.store(true, std::memory_order_release);

    if (!spin_until(
          [&] {
            return notifications_done.load(std::memory_order_acquire) == WAITERS;
          },
          steady_clock::now() + seconds(3))) {
      fail("notify_one threads did not finish");
    }

    for (auto& t : notifiers) {
      t.join();
    }

    if (!spin_until(
          [&] {
            return done.load(std::memory_order_acquire) == WAITERS;
          },
          steady_clock::now() + seconds(4))) {
      // Exactly WAITERS notifications were issued after WAITERS waiters had
      // published themselves.  A correct implementation must not retain a
      // waiter.  If notify_all releases the remaining threads, the one-by-one
      // notifications were lost or misdirected during the race.
      notifier.notify_all();

      if (spin_until(
            [&] {
              return done.load(std::memory_order_acquire) == WAITERS;
            },
            steady_clock::now() + seconds(2))) {
        for (auto& t : waiters) {
          t.join();
        }
        fail("lost notify_one while racing commit_wait with prewaiters");
      }

      fail("waiters remained blocked after matching notify_one calls");
    }

    for (auto& t : waiters) {
      t.join();
    }

    if (notifier.num_waiters() != 0) {
      fail("notifier retained committed waiters after all waiters returned");
    }
  }

  return 0;
}

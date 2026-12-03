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

static std::chrono::steady_clock::time_point g_deadline;

template <typename Pred>
static void wait_until_or_fail(Pred pred, const char* why, int ms = 5000) {
  auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
  if (end > g_deadline) {
    end = g_deadline;
  }

  int spins = 0;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= end) {
      fail(why);
    }
    if ((++spins & 127) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    else {
      std::this_thread::yield();
    }
  }
}

static void small_jitter(unsigned x) {
  unsigned n = (x * 1103515245u + 12345u) & 255u;
  for (unsigned i = 0; i < n; ++i) {
    if ((i & 15u) == 0u) {
      std::this_thread::yield();
    }
    else {
      asm volatile("" ::: "memory");
    }
  }
}

// Deterministically exercises notification of pre-waiters.
// The earlier test waited until every thread had fully committed before
// notifying, so it mostly tested only the easy "already parked" path.
static void prewait_round(int round, size_t N, size_t notify_count) {

  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> prepared {0};
  std::atomic<int> release_commit {0};
  std::atomic<int> woke {0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for (size_t i = 0; i < N; ++i) {
    threads.emplace_back([&, i] {
      notifier.prepare_wait(i);
      prepared.fetch_add(1, std::memory_order_release);

      while (release_commit.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
      }

      notifier.commit_wait(i);
      woke.fetch_add(1, std::memory_order_acq_rel);
    });
  }

  wait_until_or_fail(
    [&] {
      return prepared.load(std::memory_order_acquire) == static_cast<int>(N);
    },
    "timeout waiting for all waiters to enter pre-wait state"
  );

  if (notifier.num_waiters() != 0) {
    fail("pre-waiters were incorrectly counted as committed waiters");
  }

  if (notify_count == 1) {
    notifier.notify_one();
  }
  else if (notify_count >= N) {
    notifier.notify_all();
    notify_count = N;
  }
  else {
    notifier.notify_n(notify_count);
  }

  if (notifier.num_waiters() != 0) {
    fail("notify of pre-waiters created committed waiters before commit");
  }

  release_commit.store(1, std::memory_order_release);

  wait_until_or_fail(
    [&] {
      int w = woke.load(std::memory_order_acquire);
      if (w > static_cast<int>(notify_count)) {
        fail("too many pre-waiters returned after partial notification");
      }
      return w == static_cast<int>(notify_count) &&
             notifier.num_waiters() == N - notify_count;
    },
    "timeout waiting for notified pre-waiters to return"
  );

  auto observe_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
  while (std::chrono::steady_clock::now() < observe_until) {
    if (woke.load(std::memory_order_acquire) != static_cast<int>(notify_count)) {
      fail("unexpected extra pre-waiter returned before cleanup");
    }
    if (notifier.num_waiters() != N - notify_count) {
      fail("committed waiter count changed unexpectedly before cleanup");
    }
    std::this_thread::yield();
  }

  if (notify_count < N) {
    notifier.notify_all();

    wait_until_or_fail(
      [&] {
        return woke.load(std::memory_order_acquire) == static_cast<int>(N);
      },
      "timeout during cleanup notify_all"
    );
  }

  for (auto& t : threads) {
    t.join();
  }

  if (woke.load(std::memory_order_acquire) != static_cast<int>(N)) {
    fail("wrong final wake count in prewait round");
  }

  if (notifier.num_waiters() != 0) {
    fail("waiters remain after prewait round");
  }
}

// Racy predicate round.
// All waiters observe the predicate as false, then are released at once.
// The notifier sets the predicate and calls notify_all while waiters are racing
// through prepare_wait, predicate re-check, and commit_wait.  A correct
// two-phase notifier must not lose this wakeup: every waiter either observes
// the predicate on the re-check and cancels, or is observed by notify_all.
static void predicate_race_round(int round, size_t N, unsigned mode) {

  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> predicate {0};
  std::atomic<int> ready_after_false_check {0};
  std::atomic<int> go {0};
  std::atomic<int> done {0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for (size_t i = 0; i < N; ++i) {
    threads.emplace_back([&, i] {
      if (predicate.load(std::memory_order_seq_cst) == 0) {
        ready_after_false_check.fetch_add(1, std::memory_order_release);

        while (go.load(std::memory_order_acquire) == 0) {
          std::this_thread::yield();
        }

        small_jitter(static_cast<unsigned>(round * 131u + i * 17u + mode));

        notifier.prepare_wait(i);

        small_jitter(static_cast<unsigned>(round * 977u + i * 29u + mode * 7u));

        if (predicate.load(std::memory_order_seq_cst) == 0) {
          notifier.commit_wait(i);
        }
        else {
          notifier.cancel_wait(i);
        }
      }

      if (predicate.load(std::memory_order_seq_cst) == 0) {
        fail("waiter returned while predicate was still false");
      }

      done.fetch_add(1, std::memory_order_acq_rel);
    });
  }

  wait_until_or_fail(
    [&] {
      return ready_after_false_check.load(std::memory_order_acquire) == static_cast<int>(N);
    },
    "timeout waiting for waiters to pass initial false predicate check"
  );

  go.store(1, std::memory_order_release);

  if (mode == 0) {
    // Notify immediately after releasing the waiters.
  }
  else if (mode == 1) {
    std::this_thread::yield();
  }
  else if (mode == 2) {
    small_jitter(static_cast<unsigned>(round * 313u + 11u));
  }
  else {
    while (notifier.num_waiters() == 0 &&
           done.load(std::memory_order_acquire) == 0) {
      std::this_thread::yield();
      break;
    }
  }

  predicate.store(1, std::memory_order_seq_cst);
  notifier.notify_all();

  wait_until_or_fail(
    [&] {
      return done.load(std::memory_order_acquire) == static_cast<int>(N);
    },
    "lost wakeup: predicate is true but some waiters did not return"
  );

  for (auto& t : threads) {
    t.join();
  }

  if (notifier.num_waiters() != 0) {
    fail("waiters remain after predicate race round");
  }
}

int main() {

  const auto start = std::chrono::steady_clock::now();
  g_deadline = start + std::chrono::seconds(23);

  int round = 0;

  while (round < 10000) {
    if (std::chrono::steady_clock::now() + std::chrono::milliseconds(5500) >= g_deadline) {
      break;
    }

    switch (round % 10) {
      case 0:
        prewait_round(round, 2, 1);
        break;
      case 1:
        prewait_round(round, 3, 2);
        break;
      case 2:
        prewait_round(round, 8, 8);
        break;
      case 3:
        prewait_round(round, 16, 1);
        break;
      case 4:
        prewait_round(round, 32, 16);
        break;
      case 5:
        prewait_round(round, 64, 63);
        break;
      case 6:
        predicate_race_round(round, 32, 0);
        break;
      case 7:
        predicate_race_round(round, 64, 1);
        break;
      case 8:
        predicate_race_round(round, 64, 2);
        break;
      case 9:
        predicate_race_round(round, 64, 3);
        break;
    }

    ++round;
  }

  return 0;
}

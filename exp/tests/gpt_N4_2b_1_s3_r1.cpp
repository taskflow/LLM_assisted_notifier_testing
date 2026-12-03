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

constexpr auto PHASE_TIMEOUT = std::chrono::seconds(5);
constexpr int MAX_ROUNDS = 1000;

template <typename P>
void wait_until(P&& pred, const char* why) {
  const auto deadline = Clock::now() + PHASE_TIMEOUT;

  while (!pred()) {
    if (Clock::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

void check_count_stays_exact(std::atomic<int>& count, int expected, const char* why) {
  const auto until = Clock::now() + std::chrono::milliseconds(20);

  while (Clock::now() < until) {
    const int n = count.load(std::memory_order_seq_cst);
    if (n != expected) {
      fail(why);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

// Exercise the exact window the previous test avoided:
//
//   waiter:   prepare_wait()
//             <held in pre-wait state>
//   notifier: predicate becomes true, notify_one()
//             another consumer steals the predicate before waiter rechecks
//   waiter:   predicate is false again, so commit_wait()
//
// A correct notifier must treat the pre-wait notification as consumed and make
// commit_wait return immediately.  The buggy implementation spins forever in
// commit_wait after the epoch has already advanced.
void run_prewait_notify_one_round() {
  tf::NonblockingNotifier notifier(1);

  std::atomic<int> phase {0};       // 0=start, 1=prepared, 2=returned
  std::atomic<int> tokens {0};      // user-side predicate
  std::atomic<bool> go_commit {false};

  std::thread waiter([&] {
    if (tokens.load(std::memory_order_acquire) != 0) {
      fail("predicate unexpectedly true before prepare_wait");
    }

    notifier.prepare_wait(0);

    phase.store(1, std::memory_order_release);

    while (!go_commit.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }

    // Follow the documented two-phase protocol.  The predicate was made true
    // before notify_one, but was stolen before this recheck, so this waiter must
    // commit.  Since notify_one already consumed this pre-waiter, commit_wait
    // should return without parking.
    if (tokens.load(std::memory_order_acquire) != 0) {
      notifier.cancel_wait(0);
    }
    else {
      notifier.commit_wait(0);
    }

    phase.store(2, std::memory_order_release);
  });

  wait_until([&] {
    return phase.load(std::memory_order_acquire) == 1;
  }, "timeout waiting for waiter to enter pre-wait state");

  if (notifier.num_waiters() != 0) {
    fail("pre-waiter was reported as a committed waiter");
  }

  tokens.store(1, std::memory_order_release);
  notifier.notify_one();

  // Simulate another consumer taking the work before the pre-waiter rechecks
  // the predicate.
  tokens.store(0, std::memory_order_release);

  go_commit.store(true, std::memory_order_release);

  wait_until([&] {
    return phase.load(std::memory_order_acquire) == 2;
  }, "commit_wait did not return after pre-wait notify_one");

  waiter.join();

  if (notifier.num_waiters() != 0) {
    fail("waiter remained registered after pre-wait notify_one");
  }
}

// Batch version for notify_n.  All waiters are held after prepare_wait, then
// notify_n is issued while they are still pre-waiters.  Exactly K of them should
// be released by that notification; the rest are cleaned up with notify_all.
void run_prewait_notify_n_round(int round) {
  constexpr int W = 12;
  const int K = 1 + (round % (W - 1));

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> ready {0};
  std::atomic<int> done {0};
  std::atomic<int> tokens {0};
  std::atomic<bool> go_commit {false};

  std::vector<std::thread> threads;
  threads.reserve(W);

  for (int i = 0; i < W; ++i) {
    threads.emplace_back([&, i] {
      notifier.prepare_wait(static_cast<size_t>(i));

      ready.fetch_add(1, std::memory_order_seq_cst);

      while (!go_commit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      if (tokens.load(std::memory_order_acquire) != 0) {
        notifier.cancel_wait(static_cast<size_t>(i));
      }
      else {
        notifier.commit_wait(static_cast<size_t>(i));
      }

      const int old = done.fetch_add(1, std::memory_order_seq_cst);
      if (old < 0 || old >= W) {
        fail("invalid completion count");
      }
    });
  }

  wait_until([&] {
    const int n = ready.load(std::memory_order_seq_cst);
    if (n > W) {
      fail("too many prepared waiters");
    }
    return n == W;
  }, "timeout waiting for all waiters to enter pre-wait state");

  if (notifier.num_waiters() != 0) {
    fail("pre-waiters were reported as committed waiters before notify_n");
  }

  tokens.store(K, std::memory_order_release);
  notifier.notify_n(static_cast<size_t>(K));

  // All notified work is stolen before the waiters get to recheck.
  tokens.store(0, std::memory_order_release);

  go_commit.store(true, std::memory_order_release);

  wait_until([&] {
    const int n = done.load(std::memory_order_seq_cst);
    if (n > K) {
      fail("notify_n released too many pre-waiters");
    }
    return n == K;
  }, "timeout waiting for notify_n pre-wait releases");

  check_count_stays_exact(done, K, "completion count changed before cleanup notify_all");

  notifier.notify_all();

  wait_until([&] {
    return done.load(std::memory_order_seq_cst) == W;
  }, "timeout during notify_n cleanup notify_all");

  for (auto& t : threads) {
    t.join();
  }

  if (notifier.num_waiters() != 0) {
    fail("waiters remained after notify_n cleanup");
  }
}

// Same pre-wait race, but through notify_all.
void run_prewait_notify_all_round() {
  constexpr int W = 12;

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> ready {0};
  std::atomic<int> done {0};
  std::atomic<int> tokens {0};
  std::atomic<bool> go_commit {false};

  std::vector<std::thread> threads;
  threads.reserve(W);

  for (int i = 0; i < W; ++i) {
    threads.emplace_back([&, i] {
      notifier.prepare_wait(static_cast<size_t>(i));

      ready.fetch_add(1, std::memory_order_seq_cst);

      while (!go_commit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      if (tokens.load(std::memory_order_acquire) != 0) {
        notifier.cancel_wait(static_cast<size_t>(i));
      }
      else {
        notifier.commit_wait(static_cast<size_t>(i));
      }

      const int old = done.fetch_add(1, std::memory_order_seq_cst);
      if (old < 0 || old >= W) {
        fail("invalid completion count after notify_all");
      }
    });
  }

  wait_until([&] {
    const int n = ready.load(std::memory_order_seq_cst);
    if (n > W) {
      fail("too many prepared waiters before notify_all");
    }
    return n == W;
  }, "timeout waiting for all waiters to enter pre-wait state before notify_all");

  if (notifier.num_waiters() != 0) {
    fail("pre-waiters were reported as committed waiters before notify_all");
  }

  tokens.store(W, std::memory_order_release);
  notifier.notify_all();

  // Again, simulate the predicate being consumed before waiters recheck.
  tokens.store(0, std::memory_order_release);

  go_commit.store(true, std::memory_order_release);

  wait_until([&] {
    return done.load(std::memory_order_seq_cst) == W;
  }, "timeout waiting for notify_all pre-wait releases");

  for (auto& t : threads) {
    t.join();
  }

  if (notifier.num_waiters() != 0) {
    fail("waiters remained after pre-wait notify_all");
  }
}

void run_round(int round) {
  run_prewait_notify_one_round();
  run_prewait_notify_n_round(round);
  run_prewait_notify_all_round();
}

}  // namespace

int main() {
  const auto stop = Clock::now() + std::chrono::seconds(22);

  for (int round = 0; round < MAX_ROUNDS; ++round) {
    if (Clock::now() >= stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    run_round(round);
  }

  return 0;
}

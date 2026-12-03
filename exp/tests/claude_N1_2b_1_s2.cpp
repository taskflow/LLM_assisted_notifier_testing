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

// ---------------------------------------------------------------------------
// Lost-wakeup stress test for tf::NonblockingNotifier
//
// Each round:
//   (1) every worker thread executes the two-phase wait protocol and is forced
//       all the way into the *committed* waiter state (verified through
//       num_waiters() == N and a short quiescence window);
//   (2) the main thread publishes the predicate and notifies exactly K waiters
//       (notify_one / notify_n / notify_all / K x notify_one);
//   (3) the test asserts that *exactly* K threads wake up: not fewer (that is
//       a lost wakeup, detected via a timeout) and not more (spurious wakeup),
//       and that exactly N-K waiters remain committed;
//   (4) the remaining waiters are released with notify_all and again the exact
//       count is checked.
//
// All waits are bounded by timeouts so a deadlock is reported rather than hung.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <random>

using clk = std::chrono::steady_clock;

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  int N = (hc == 0) ? 8 : static_cast<int>(hc);
  if (N < 4)  N = 4;
  if (N > 16) N = 16;

  tf::NonblockingNotifier notifier(static_cast<size_t>(N));

  std::atomic<uint64_t> go{0};        // round the workers are allowed to enter
  std::atomic<uint64_t> released{0};  // the wait predicate (per round)
  std::atomic<int>      woken{0};     // number of threads out of commit_wait
  std::atomic<bool>     stop{false};

  auto worker = [&](size_t id) {
    for (uint64_t r = 1;; ++r) {
      // wait for the main thread to open this round
      while (go.load(std::memory_order_acquire) < r) {
        if (stop.load(std::memory_order_acquire)) {
          return;
        }
        std::this_thread::yield();
      }
      // two-phase wait protocol
      notifier.prepare_wait(id);
      if (released.load(std::memory_order_acquire) >= r) {  // predicate re-check
        notifier.cancel_wait(id);
      }
      else {
        notifier.commit_wait(id);
      }
      woken.fetch_add(1, std::memory_order_acq_rel);
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(N));
  for (int i = 0; i < N; ++i) {
    threads.emplace_back(worker, static_cast<size_t>(i));
  }

  const auto T_START      = clk::now();
  const auto ROUND_CUTOFF = T_START + std::chrono::seconds(15);
  const auto WAIT_TMO     = std::chrono::seconds(3);

  // wait until woken == target; returns false on timeout (deadlock/lost wakeup)
  auto wait_woken = [&](int target) -> bool {
    auto dl = clk::now() + WAIT_TMO;
    for (;;) {
      int v = woken.load(std::memory_order_acquire);
      if (v > target) {
        fail("more threads woke up than were notified");
      }
      if (v == target) {
        return true;
      }
      if (clk::now() > dl) {
        return false;
      }
      std::this_thread::yield();
    }
  };

  std::mt19937 rng(20240607u);

  const uint64_t MAX_ROUNDS = 3000;
  uint64_t round = 1;

  for (; round <= MAX_ROUNDS; ++round) {

    if (clk::now() > ROUND_CUTOFF) {
      break;
    }

    std::fprintf(stderr, "ROUND %llu\n", static_cast<unsigned long long>(round));

    woken.store(0, std::memory_order_relaxed);
    go.store(round, std::memory_order_release);

    // ------------------------------------------------------------------
    // (1) force every thread into the committed waiter state
    // ------------------------------------------------------------------
    auto dl = clk::now() + WAIT_TMO;
    for (;;) {
      if (woken.load(std::memory_order_acquire) != 0) {
        fail("a waiter returned from commit_wait before any notification");
      }
      if (notifier.num_waiters() == static_cast<size_t>(N)) {
        break;
      }
      if (clk::now() > dl) {
        fail("timeout: waiters never reached the committed waiter state");
      }
      std::this_thread::yield();
    }

    // short quiescence window: nobody may leave the waiting set on its own
    std::this_thread::sleep_for(std::chrono::microseconds(200));
    if (woken.load(std::memory_order_acquire) != 0) {
      fail("a waiter woke up spontaneously before any notification");
    }
    if (notifier.num_waiters() != static_cast<size_t>(N)) {
      fail("committed waiter count changed before any notification");
    }

    // ------------------------------------------------------------------
    // (2) publish the predicate, then notify exactly K waiters
    // ------------------------------------------------------------------
    released.store(round, std::memory_order_release);

    int mode = static_cast<int>(rng() % 4u);
    int K = 1;
    switch (mode) {
      case 0:
        K = 1;
        notifier.notify_one();
        break;
      case 1:
        K = 1 + static_cast<int>(rng() % static_cast<unsigned>(N));
        notifier.notify_n(static_cast<size_t>(K));
        break;
      case 2:
        K = N;
        notifier.notify_all();
        break;
      default:
        K = 1 + static_cast<int>(rng() % static_cast<unsigned>(N));
        for (int i = 0; i < K; ++i) {
          notifier.notify_one();
        }
        break;
    }

    // ------------------------------------------------------------------
    // (3) exactly K threads must wake up
    // ------------------------------------------------------------------
    if (!wait_woken(K)) {
      fail("lost wakeup: fewer threads woke up than were notified (timeout)");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (woken.load(std::memory_order_acquire) != K) {
      fail("more threads woke up than were notified");
    }
    if (notifier.num_waiters() != static_cast<size_t>(N - K)) {
      fail("unexpected number of committed waiters remaining after notification");
    }

    // ------------------------------------------------------------------
    // (4) release the rest
    // ------------------------------------------------------------------
    notifier.notify_all();
    if (!wait_woken(N)) {
      fail("lost wakeup: notify_all failed to wake all remaining waiters (timeout)");
    }
    if (notifier.num_waiters() != 0) {
      fail("waiters still committed after notify_all woke everyone");
    }
  }

  stop.store(true, std::memory_order_release);
  for (auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "completed %llu rounds with %d threads, no bug found\n",
               static_cast<unsigned long long>(round - 1), N);
  return 0;
}

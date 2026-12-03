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
// Stress test for lost wakeups in tf::AtomicNotifier.
//
// Structure of one round:
//
//   1) All worker threads are released into the round.
//   2) Every worker calls prepare_wait(i) and then registers itself in a
//      counter.  A few workers (on some rounds) immediately cancel_wait().
//      The main thread waits until
//         - every worker has reported (so every prepare_wait() has happened
//           and every cancel_wait() has happened), and
//         - the notifier's own waiter count equals exactly the number of
//           threads that are going to commit.
//      This is the "committed waiter state": every committing thread is
//      registered in _state and cannot legally leave commit_wait() until the
//      epoch is bumped.
//   3) The main thread verifies that *nobody* has returned from commit_wait()
//      yet (no epoch change has happened, so returning would be a bug).
//   4) The main thread notifies (notify_all, or notify_one on some rounds).
//   5) The main thread waits, with a timeout, for exactly the expected number
//      of threads to wake up.  A timeout means a lost wakeup / deadlock.
//   6) The notifier's waiter count must be back to zero.
//
// Different delay patterns are used before notifying so that both
// "already blocked in futex" and "between prepare_wait and commit_wait"
// interleavings are exercised.
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static const std::chrono::seconds  TOTAL_BUDGET(15);
static const std::chrono::milliseconds WAKE_TIMEOUT(2000);
static const std::chrono::milliseconds READY_TIMEOUT(5000);
static const int MAX_ROUNDS = 5000;

struct Shared {
  explicit Shared(int n) : notifier(static_cast<size_t>(n)), nthreads(n) {}
  tf::AtomicNotifier notifier;
  int nthreads;
  std::atomic<int> go{0};       // round number to run; -1 == quit
  std::atomic<int> ready{0};    // threads that finished prepare_wait (+cancel)
  std::atomic<int> woken{0};    // threads that returned from commit_wait
  std::atomic<int> canceled{0}; // threads that canceled this round
};

// true if a thread with the given id cancels instead of committing on `round`
static inline bool cancels(int round, int id) {
  return (round % 5 == 4) && (id % 3 == 0);
}

// spin/sleep until counter >= target, or timeout
static bool wait_at_least(std::atomic<int>& c, int target,
                          std::chrono::milliseconds timeout) {
  const auto deadline = clk::now() + timeout;
  for (long spins = 0;; ++spins) {
    if (c.load(std::memory_order_acquire) >= target) {
      return true;
    }
    if ((spins & 0xFF) == 0xFF) {
      if (clk::now() > deadline) {
        return false;
      }
    }
    if (spins < 8192) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
}

static void worker(Shared* s, int id) {
  for (int r = 1;; ++r) {
    // wait for this round to be released (or for termination)
    for (;;) {
      int g = s->go.load(std::memory_order_acquire);
      if (g < 0) {
        return;
      }
      if (g >= r) {
        break;
      }
      s->go.wait(g, std::memory_order_relaxed);
    }

    const bool cancel = cancels(r, id);

    s->notifier.prepare_wait(static_cast<size_t>(id));

    if (cancel) {
      s->notifier.cancel_wait(static_cast<size_t>(id));
      s->canceled.fetch_add(1, std::memory_order_release);
      s->ready.fetch_add(1, std::memory_order_release);
    }
    else {
      // publish that we are a registered (committed) waiter
      s->ready.fetch_add(1, std::memory_order_release);

      // small per-thread jitter so that some rounds see notifications
      // arriving between prepare_wait() and commit_wait()
      const int spin = (id * 13 + r * 7) % 23;
      for (int k = 0; k < spin; ++k) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
      }

      s->notifier.commit_wait(static_cast<size_t>(id));
      s->woken.fetch_add(1, std::memory_order_release);
    }
  }
}

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  int nthreads = static_cast<int>(hw);
  if (nthreads < 4) nthreads = 4;
  if (nthreads > 8) nthreads = 8;

  Shared s(nthreads);

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(nthreads));
  for (int i = 0; i < nthreads; ++i) {
    threads.emplace_back(worker, &s, i);
  }

  const auto start = clk::now();

  for (int round = 1; round <= MAX_ROUNDS; ++round) {

    if (clk::now() - start > TOTAL_BUDGET) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    // how many threads will cancel / commit this round
    int expected_cancel = 0;
    for (int i = 0; i < nthreads; ++i) {
      if (cancels(round, i)) ++expected_cancel;
    }
    const int expected_waiters = nthreads - expected_cancel;

    s.ready.store(0, std::memory_order_relaxed);
    s.woken.store(0, std::memory_order_relaxed);
    s.canceled.store(0, std::memory_order_relaxed);

    // release the round
    s.go.store(round, std::memory_order_release);
    s.go.notify_all();

    // ---- (1) force everyone into the committed waiter state ---------------
    if (!wait_at_least(s.ready, nthreads, READY_TIMEOUT)) {
      std::fprintf(stderr, "round %d: only %d/%d threads reached prepare_wait\n",
                   round, s.ready.load(), nthreads);
      fail("threads never reached the committed waiter state (prepare_wait stuck)");
    }

    if (s.canceled.load(std::memory_order_acquire) != expected_cancel) {
      fail("unexpected number of cancel_wait() calls");
    }

    // the notifier must now report exactly the committing threads as waiters
    {
      const auto deadline = clk::now() + std::chrono::milliseconds(500);
      for (;;) {
        const size_t nw = s.notifier.num_waiters();
        if (nw == static_cast<size_t>(expected_waiters)) {
          break;
        }
        if (clk::now() > deadline) {
          std::fprintf(stderr,
            "round %d: notifier reports %zu waiters, expected %d\n",
            round, nw, expected_waiters);
          fail("notifier waiter count wrong before notification");
        }
        std::this_thread::yield();
      }
    }

    // ---- (3) nobody may have left commit_wait(): no epoch bump yet -------
    if (s.woken.load(std::memory_order_acquire) != 0) {
      fail("thread returned from commit_wait() before any notification");
    }

    // delay pattern: cover "still racing" and "deeply blocked" cases
    switch (round % 4) {
      case 0:
        break;                                                   // no delay
      case 1:
        std::this_thread::yield();
        break;
      case 2:
        std::this_thread::sleep_for(std::chrono::microseconds(300));
        break;
      default:
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        break;
    }

    if (s.woken.load(std::memory_order_acquire) != 0) {
      fail("thread returned from commit_wait() before any notification");
    }

    // ---- (4)+(5) notify and wait with a timeout --------------------------
    if (round % 5 == 2) {
      // notify_one must wake at least one committed waiter
      s.notifier.notify_one();
      if (!wait_at_least(s.woken, 1, WAKE_TIMEOUT)) {
        std::fprintf(stderr, "round %d: notify_one woke 0 of %d waiters\n",
                     round, expected_waiters);
        fail("notify_one() failed to wake any committed waiter (lost wakeup)");
      }
      // drain the remaining waiters so the round can complete
      const auto deadline = clk::now() + WAKE_TIMEOUT;
      while (s.woken.load(std::memory_order_acquire) < expected_waiters) {
        if (clk::now() > deadline) {
          std::fprintf(stderr, "round %d: %d/%d threads woke after repeated notify_all\n",
                       round, s.woken.load(), expected_waiters);
          fail("waiters stayed blocked despite repeated notify_all() (lost wakeup)");
        }
        s.notifier.notify_all();
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
    }
    else {
      s.notifier.notify_all();
      if (!wait_at_least(s.woken, expected_waiters, WAKE_TIMEOUT)) {
        std::fprintf(stderr, "round %d: only %d/%d committed waiters woke up\n",
                     round, s.woken.load(), expected_waiters);
        fail("notify_all() failed to wake all committed waiters (lost wakeup / deadlock)");
      }
    }

    // ---- exactly the expected number of threads woke up ------------------
    std::this_thread::sleep_for(std::chrono::microseconds(100));
    const int w = s.woken.load(std::memory_order_acquire);
    if (w != expected_waiters) {
      std::fprintf(stderr, "round %d: %d threads woke up, expected exactly %d\n",
                   round, w, expected_waiters);
      fail("wrong number of threads woke up");
    }

    // ---- (6) the notifier must be drained --------------------------------
    const size_t left = s.notifier.num_waiters();
    if (left != 0) {
      std::fprintf(stderr, "round %d: notifier still reports %zu waiters\n",
                   round, left);
      fail("notifier waiter count did not return to zero after all wakeups");
    }
  }

  // terminate workers
  s.go.store(-1, std::memory_order_release);
  s.go.notify_all();
  for (auto& t : threads) {
    t.join();
  }

  if (s.notifier.num_waiters() != 0) {
    fail("notifier has leftover waiters at shutdown");
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

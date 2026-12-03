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
//   1) N threads rendezvous on a spin barrier and then all enter the
//      two-phase wait protocol (prepare_wait -> predicate recheck ->
//      commit_wait) at (nearly) the same time.  This makes the pre-waiter
//      tickets be handed out concurrently and the commit order random,
//      which is exactly the window where a lost/mis-ordered wakeup shows up.
//   2) The main thread waits (with a timeout) until *all* N threads are
//      committed waiters (num_waiters() == N).  Only then is the predicate
//      published and a notification issued, so there is no ambiguity about
//      how many threads must wake up.
//   3) Exactly K threads must return from commit_wait(): not fewer (lost
//      wakeup / deadlock, caught by a timeout) and not more (over-wakeup,
//      caught by a grace period).
//   4) The remaining waiters are released with notify_all() and joined.
// ---------------------------------------------------------------------------

using clock_type = std::chrono::steady_clock;

static constexpr size_t NTHREADS = 8;

template <typename P>
static bool spin_until(P&& pred, std::chrono::milliseconds timeout) {
  const auto deadline = clock_type::now() + timeout;
  for (;;) {
    if (pred()) {
      return true;
    }
    if (clock_type::now() > deadline) {
      return pred();
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

int main() {

  using namespace std::chrono_literals;

  const size_t N = NTHREADS;

  const auto commit_timeout = 4000ms;   // time allowed for all threads to park
  const auto wake_timeout   = 3000ms;   // time allowed for notified threads to wake
  const auto grace          = 5ms;      // window used to detect over-wakeups

  const auto global_deadline = clock_type::now() + 10s;  // bounded total runtime

  for (int round = 0; round < 2000; ++round) {

    if (clock_type::now() > global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    // NOTE: allocated on the stack of main; fail() calls std::exit which does
    // not unwind, so the notifier destructor (with its own assertions) is not
    // run while worker threads may still be spinning inside it.
    tf::NonblockingNotifier notifier(N);

    std::atomic<int>    predicate{0};
    std::atomic<size_t> woken{0};
    std::atomic<size_t> arrived{0};
    std::atomic<size_t> cancels{0};

    std::vector<std::thread> threads;
    threads.reserve(N);

    for (size_t i = 0; i < N; ++i) {
      threads.emplace_back([&, i] {
        // rendezvous so that all threads enter prepare_wait concurrently
        arrived.fetch_add(1, std::memory_order_acq_rel);
        while (arrived.load(std::memory_order_acquire) < N) {
          std::this_thread::yield();
        }

        notifier.prepare_wait(i);
        if (predicate.load(std::memory_order_seq_cst)) {
          // Cannot happen in this test: the predicate is only published after
          // every thread is already a committed waiter.
          notifier.cancel_wait(i);
          cancels.fetch_add(1, std::memory_order_relaxed);
        }
        else {
          notifier.commit_wait(i);
        }
        woken.fetch_add(1, std::memory_order_acq_rel);
      });
    }

    // ---- (1) force every thread into the committed waiter state ------------
    if (!spin_until([&] { return notifier.num_waiters() == N; }, commit_timeout)) {
      std::fprintf(stderr,
        "only %zu of %zu threads reached the committed waiter state; "
        "%zu already returned from wait\n",
        notifier.num_waiters(), N, woken.load());
      // (2) the timeout above is the deadlock detector
      fail("threads never became committed waiters (livelock/lost wakeup in the wait protocol)");
    }

    if (woken.load(std::memory_order_acquire) != 0) {
      fail("a thread returned from commit_wait() before any notification was issued");
    }

    // ---- decide how many waiters to notify --------------------------------
    size_t K = 0;
    const int mode = round % 3;

    predicate.store(1, std::memory_order_seq_cst);   // publish the predicate

    switch (mode) {
      case 0:
        K = 1;
        notifier.notify_one();
      break;

      case 1:
        K = 1 + static_cast<size_t>((round / 3)) % (N - 1);   // 1 .. N-1
        notifier.notify_n(K);
      break;

      default:
        K = N;
        notifier.notify_all();
      break;
    }

    // ---- (3) exactly K threads must wake up -------------------------------
    if (!spin_until([&] { return woken.load(std::memory_order_acquire) >= K; },
                    wake_timeout)) {
      std::fprintf(stderr,
        "notified %zu waiter(s) but only %zu woke up (mode=%d, committed=%zu)\n",
        K, woken.load(), mode, notifier.num_waiters());
      fail("lost wakeup: fewer threads woke up than were notified");
    }

    std::this_thread::sleep_for(grace);

    const size_t w = woken.load(std::memory_order_acquire);
    if (w != K) {
      std::fprintf(stderr, "expected exactly %zu wakeup(s), observed %zu (mode=%d)\n",
                   K, w, mode);
      fail("too many threads woke up from a single notification");
    }

    const size_t remaining = notifier.num_waiters();
    if (remaining != N - K) {
      std::fprintf(stderr, "expected %zu committed waiter(s) left, observed %zu (mode=%d)\n",
                   N - K, remaining, mode);
      fail("inconsistent committed-waiter count after notification");
    }

    // ---- release everybody else ------------------------------------------
    if (K < N) {
      notifier.notify_all();
      if (!spin_until([&] { return woken.load(std::memory_order_acquire) == N; },
                      wake_timeout)) {
        std::fprintf(stderr, "after notify_all(): %zu of %zu threads woke up, %zu still parked\n",
                     woken.load(), N, notifier.num_waiters());
        fail("lost wakeup: notify_all() left waiters parked forever");
      }
    }

    for (auto& t : threads) {
      t.join();
    }

    if (cancels.load(std::memory_order_relaxed) != 0) {
      fail("a waiter cancelled its wait although the predicate was published only after full commit");
    }

    if (woken.load(std::memory_order_acquire) != N) {
      fail("not all threads returned from the wait protocol");
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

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
// Stress test for lost wakeups in tf::NonblockingNotifier.
//
// Phase 1 (deterministic, exact-count test):
//   * every worker enters the two-phase wait protocol and parks
//   * the main thread waits until num_waiters() == N, i.e. *all* workers are
//     committed waiters (not just pre-waiters) -> requirement (1)
//   * only then the predicate is published and a notify is issued
//   * the main thread waits, with a timeout, for exactly the expected number
//     of wakeups -> requirements (2) and (3)
//   * it then verifies that no *extra* thread woke up and that the rest can
//     still be woken by notify_all()
//
// Phase 2 (racy producer/consumer):
//   * exercises the pre-waiter / committed-waiter race window; a lost wakeup
//     shows up as consumers stalling while work is pending (detected by a
//     timeout, never by an unbounded block).
// ---------------------------------------------------------------------------

#include <mutex>
#include <condition_variable>
#include <algorithm>

namespace {

using Clock = std::chrono::steady_clock;
Clock::time_point g_start;

double elapsed_s() {
  return std::chrono::duration<double>(Clock::now() - g_start).count();
}

// simple reusable barrier (mutex/condvar based; independent of the notifier)
class Barrier {
 public:
  explicit Barrier(unsigned n) : _n(n) {}
  void arrive_and_wait() {
    std::unique_lock<std::mutex> lk(_m);
    unsigned g = _gen;
    if (++_waiting == _n) {
      _waiting = 0;
      ++_gen;
      _cv.notify_all();
    } else {
      _cv.wait(lk, [&] { return _gen != g; });
    }
  }
 private:
  std::mutex _m;
  std::condition_variable _cv;
  unsigned _n;
  unsigned _waiting {0};
  unsigned _gen {0};
};

constexpr auto TIMEOUT = std::chrono::seconds(3);

}  // namespace

int main() {

  g_start = Clock::now();

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;
  const size_t N = std::min<size_t>(std::max<size_t>(hc, 4), 8);

  int round = 0;

  // -------------------------------------------------------------------------
  // Phase 1: all threads committed, then notify, then count exactly.
  // -------------------------------------------------------------------------
  {
    tf::NonblockingNotifier notifier(N);

    std::atomic<int>  woke {0};
    std::atomic<int>  early {0};
    std::atomic<bool> pred {false};
    std::atomic<bool> quit {false};

    Barrier start(static_cast<unsigned>(N + 1));
    Barrier fin(static_cast<unsigned>(N + 1));

    std::vector<std::thread> ts;
    ts.reserve(N);
    for (size_t i = 0; i < N; ++i) {
      ts.emplace_back([&, i] {
        for (;;) {
          start.arrive_and_wait();
          if (quit.load(std::memory_order_acquire)) {
            return;
          }
          notifier.prepare_wait(i);
          if (pred.load(std::memory_order_seq_cst)) {
            // cannot happen in this phase (the predicate is published only
            // after every thread is a committed waiter), but stay correct.
            notifier.cancel_wait(i);
            early.fetch_add(1, std::memory_order_relaxed);
          } else {
            notifier.commit_wait(i);
          }
          woke.fetch_add(1, std::memory_order_acq_rel);
          fin.arrive_and_wait();
        }
      });
    }

    auto wait_count = [&](int target, const char* why) {
      auto dl = Clock::now() + TIMEOUT;
      for (;;) {
        int c = woke.load(std::memory_order_acquire);
        if (c >= target) return;
        if (Clock::now() > dl) {
          std::fprintf(stderr,
                       "  timeout: %d of %d threads woke up (round %d)\n",
                       c, target, round);
          fail(why);
        }
        std::this_thread::yield();
      }
    };

    auto check_no_extra = [&](int target) {
      auto dl = Clock::now() + std::chrono::microseconds(400);
      while (Clock::now() < dl) {
        int c = woke.load(std::memory_order_acquire);
        if (c > target) {
          std::fprintf(stderr,
                       "  %d threads woke up but only %d were notified "
                       "(round %d)\n", c, target, round);
          fail("more threads woke up than were notified");
        }
        std::this_thread::yield();
      }
    };

    const int R1 = 500;
    for (int r = 0; r < R1; ++r, ++round) {

      if (elapsed_s() > 8.0) break;

      std::fprintf(stderr, "ROUND %d\n", round);

      woke.store(0, std::memory_order_relaxed);
      early.store(0, std::memory_order_relaxed);
      pred.store(false, std::memory_order_seq_cst);

      // release the workers into the wait protocol
      start.arrive_and_wait();

      // (1) force every thread into the *committed* waiter state
      {
        auto dl = Clock::now() + TIMEOUT;
        for (;;) {
          size_t nw = notifier.num_waiters();
          if (nw == N) break;
          if (Clock::now() > dl) {
            std::fprintf(stderr,
                         "  only %zu of %zu threads became committed waiters "
                         "(round %d)\n", nw, N, round);
            fail("threads never reached the committed waiter state");
          }
          std::this_thread::yield();
        }
      }

      // publish the predicate, then notify
      pred.store(true, std::memory_order_seq_cst);

      int expected = 0;
      const int mode = r % 3;
      if (mode == 0) {
        notifier.notify_all();
        expected = static_cast<int>(N);
      } else if (mode == 1) {
        notifier.notify_one();
        expected = 1;
      } else {
        int k = 1 + (r / 3) % static_cast<int>(N - 1);   // 1 <= k <= N-1
        notifier.notify_n(static_cast<size_t>(k));
        expected = k;
      }

      // (2)+(3) exactly `expected` threads must wake, within the timeout
      wait_count(expected, "lost wakeup: notified waiters did not wake up");

      if (early.load(std::memory_order_relaxed) == 0) {
        if (expected < static_cast<int>(N)) {
          check_no_extra(expected);
        }
      }

      // wake the remaining committed waiters
      if (expected < static_cast<int>(N)) {
        notifier.notify_all();
        wait_count(static_cast<int>(N),
                   "lost wakeup: notify_all() failed to wake the remaining waiters");
      }

      // everybody returned from commit_wait -> nobody may still be registered
      if (notifier.num_waiters() != 0) {
        std::fprintf(stderr, "  num_waiters()=%zu after all threads woke "
                             "(round %d)\n", notifier.num_waiters(), round);
        fail("thread returned from commit_wait while still counted as a waiter");
      }

      fin.arrive_and_wait();
    }

    quit.store(true, std::memory_order_release);
    start.arrive_and_wait();
    for (auto& t : ts) t.join();
  }

  // -------------------------------------------------------------------------
  // Phase 2: racy producer/consumer (pre-waiter window).
  // -------------------------------------------------------------------------
  {
    tf::NonblockingNotifier notifier(N);

    std::atomic<long long> items {0};
    std::atomic<long long> consumed {0};
    std::atomic<bool>      stop {false};
    std::atomic<int>       exited {0};

    std::vector<std::thread> ts;
    ts.reserve(N);
    for (size_t i = 0; i < N; ++i) {
      ts.emplace_back([&, i] {
        for (;;) {
          // try to grab a work item
          long long v = items.load(std::memory_order_seq_cst);
          bool got = false;
          while (v > 0) {
            if (items.compare_exchange_weak(v, v - 1,
                                            std::memory_order_seq_cst,
                                            std::memory_order_seq_cst)) {
              got = true;
              break;
            }
          }
          if (got) {
            consumed.fetch_add(1, std::memory_order_release);
            continue;
          }
          if (stop.load(std::memory_order_seq_cst)) break;

          notifier.prepare_wait(i);
          if (items.load(std::memory_order_seq_cst) > 0 ||
              stop.load(std::memory_order_seq_cst)) {
            notifier.cancel_wait(i);
            continue;
          }
          notifier.commit_wait(i);
        }
        exited.fetch_add(1, std::memory_order_release);
      });
    }

    const int M = 64;
    long long produced = 0;

    for (int r = 0; r < 200 && elapsed_s() < 16.0; ++r, ++round) {

      std::fprintf(stderr, "ROUND %d\n", round);

      for (int k = 0; k < M; ++k) {
        // let everybody park once in a while so that the pop-from-stack path
        // is exercised as well
        if ((k & 15) == 15) {
          auto dl = Clock::now() + std::chrono::microseconds(200);
          while (Clock::now() < dl && notifier.num_waiters() != N) {
            std::this_thread::yield();
          }
        }
        items.fetch_add(1, std::memory_order_seq_cst);
        switch (k % 3) {
          case 0: notifier.notify_one();   break;
          case 1: notifier.notify_n(1);    break;
          default: notifier.notify_all();  break;
        }
      }
      produced += M;

      auto dl = Clock::now() + TIMEOUT;
      for (;;) {
        long long c = consumed.load(std::memory_order_acquire);
        if (c >= produced) break;
        if (Clock::now() > dl) {
          std::fprintf(stderr,
                       "  consumed=%lld produced=%lld pending=%lld "
                       "waiters=%zu (round %d)\n",
                       c, produced, items.load(), notifier.num_waiters(), round);
          fail("lost wakeup: consumers stalled while work was pending");
        }
        std::this_thread::yield();
      }

      if (consumed.load(std::memory_order_acquire) > produced) {
        fail("consumed more items than were produced");
      }
    }

    // shutdown (bounded)
    stop.store(true, std::memory_order_seq_cst);
    notifier.notify_all();
    {
      auto dl = Clock::now() + TIMEOUT;
      while (exited.load(std::memory_order_acquire) != static_cast<int>(N)) {
        if (Clock::now() > dl) {
          std::fprintf(stderr, "  %d of %zu threads exited\n",
                       exited.load(), N);
          fail("lost wakeup: threads stuck parked at shutdown");
        }
        notifier.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    for (auto& t : ts) t.join();
  }

  std::fprintf(stderr, "no bug found (%d rounds, %.2fs)\n", round, elapsed_s());
  return 0;
}

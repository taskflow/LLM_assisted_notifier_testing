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
// Structure of one round:
//   1. All N worker threads are released and each performs
//         prepare_wait(wid); commit_wait(wid);
//      (the predicate is false by construction, so every thread must park).
//   2. The main thread waits -- with a timeout -- until num_waiters() == N,
//      i.e. every thread is a *committed* waiter that has already published
//      the kWaiting state.  Nothing is notified before that point, so the
//      test only exercises the committed-waiter wake-up path.
//   3. The main thread notifies exactly k waiters (notify_all / notify_n /
//      k x notify_one) and asserts that *exactly* k threads wake up:
//        - at least k   -> otherwise a wake-up was lost (timeout -> deadlock)
//        - at most  k   -> otherwise the notifier over-notified; this is
//                          cross-checked with num_waiters() == N - k.
//   4. The remaining N - k committed waiters are then released with
//      notify_all() and all N threads must be accounted for.
//
// Every blocking wait is bounded by a timeout, and the whole run is bounded
// by a wall-clock budget well below the harness limit.
// ---------------------------------------------------------------------------

#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <cstdarg>

namespace {

using clk = std::chrono::steady_clock;

constexpr std::chrono::milliseconds WAIT_TIMEOUT{5000};   // deadlock detector
constexpr std::chrono::seconds      TIME_BUDGET{12};      // total round budget
constexpr int                       MAX_ROUNDS = 4000;

std::mutex               g_mtx;
std::condition_variable  g_cv;
std::atomic<int>         g_round{0};     // round currently released
std::atomic<bool>        g_stop{false};
std::atomic<int>         g_woke{0};      // # of commit_wait() returns this round

[[noreturn]] void failf(const char* fmt, ...) {
  static char buf[512];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  fail(buf);
}

// Bounded busy-wait; returns false on timeout.
template <typename F>
bool spin_until(F&& f, std::chrono::milliseconds timeout) {
  const auto deadline = clk::now() + timeout;
  int spins = 0;
  while (!f()) {
    if (++spins < 512) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    if ((spins & 63) == 0 && clk::now() >= deadline) {
      return f();   // final chance
    }
  }
  return true;
}

void worker(tf::NonblockingNotifier* nf, size_t wid) {
  int myround = 0;
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(g_mtx);
      g_cv.wait(lk, [&] {
        return g_stop.load(std::memory_order_relaxed) ||
               g_round.load(std::memory_order_relaxed) > myround;
      });
      if (g_stop.load(std::memory_order_relaxed)) {
        return;
      }
      myround = g_round.load(std::memory_order_relaxed);
    }

    // a bit of jitter so that threads do not commit in lock-step
    const int spins = static_cast<int>((wid * 37u + static_cast<unsigned>(myround) * 11u) % 97u);
    for (volatile int i = 0; i < spins; ++i) { }

    // The predicate for this test is always false while threads enter the
    // protocol, hence every thread must become a committed waiter.
    nf->prepare_wait(wid);
    nf->commit_wait(wid);

    g_woke.fetch_add(1, std::memory_order_acq_rel);
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  const size_t N = static_cast<size_t>(std::min(16u, std::max(4u, hw * 2u)));

  tf::NonblockingNotifier nf(N);

  std::vector<std::thread> threads;
  threads.reserve(N);
  for (size_t i = 0; i < N; ++i) {
    threads.emplace_back(worker, &nf, i);
  }

  const auto start = clk::now();
  int completed = 0;

  for (int r = 1; r <= MAX_ROUNDS; ++r) {

    if (clk::now() - start > TIME_BUDGET) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    g_woke.store(0, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(g_mtx);
      g_round.store(r, std::memory_order_relaxed);
    }
    g_cv.notify_all();

    // ---- (1) force every thread into the committed waiter state -----------
    if (!spin_until([&] { return nf.num_waiters() == N; }, WAIT_TIMEOUT)) {
      failf("round %d: only %zu of %zu threads reached the committed waiter "
            "state within %lld ms (%d thread(s) already returned from "
            "commit_wait without any notification)",
            r, nf.num_waiters(), N, (long long)WAIT_TIMEOUT.count(),
            g_woke.load(std::memory_order_acquire));
    }

    if (g_woke.load(std::memory_order_acquire) != 0) {
      failf("round %d: %d thread(s) returned from commit_wait before any "
            "notification was issued", r, g_woke.load(std::memory_order_acquire));
    }

    // ---- (2) notify exactly k committed waiters ---------------------------
    const int    mode = r % 3;
    const size_t k    = (mode == 0) ? N : (1u + static_cast<size_t>(r) % N);

    switch (mode) {
      case 0:  nf.notify_all();                                   break;
      case 1:  nf.notify_n(k);                                    break;
      default: for (size_t i = 0; i < k; ++i) { nf.notify_one(); } break;
    }

    // ---- (3) exactly k threads must wake up -------------------------------
    if (!spin_until([&] {
          return static_cast<size_t>(g_woke.load(std::memory_order_acquire)) >= k;
        }, WAIT_TIMEOUT)) {
      failf("round %d (mode %d): LOST WAKEUP - notified %zu committed waiter(s) "
            "but only %d woke up within %lld ms (num_waiters=%zu of %zu)",
            r, mode, k, g_woke.load(std::memory_order_acquire),
            (long long)WAIT_TIMEOUT.count(), nf.num_waiters(), N);
    }

    if (k < N) {
      // give any erroneous extra wake-up a chance to show up
      std::this_thread::sleep_for(std::chrono::microseconds(300));

      const size_t woke = static_cast<size_t>(g_woke.load(std::memory_order_acquire));
      if (woke != k) {
        failf("round %d (mode %d): expected exactly %zu wakeup(s) but %zu "
              "thread(s) woke up", r, mode, k, woke);
      }
      const size_t remaining = nf.num_waiters();
      if (remaining != N - k) {
        failf("round %d (mode %d): after notifying %zu of %zu committed "
              "waiters, expected %zu still parked but observed %zu",
              r, mode, k, N, N - k, remaining);
      }

      // ---- (4) release the rest -------------------------------------------
      nf.notify_all();
    }

    if (!spin_until([&] {
          return static_cast<size_t>(g_woke.load(std::memory_order_acquire)) >= N;
        }, WAIT_TIMEOUT)) {
      failf("round %d (mode %d): LOST WAKEUP on notify_all - only %d of %zu "
            "threads woke up within %lld ms (num_waiters=%zu)",
            r, mode, g_woke.load(std::memory_order_acquire), N,
            (long long)WAIT_TIMEOUT.count(), nf.num_waiters());
    }

    const size_t total = static_cast<size_t>(g_woke.load(std::memory_order_acquire));
    if (total != N) {
      failf("round %d (mode %d): %zu wakeups observed but only %zu threads exist",
            r, mode, total, N);
    }

    const size_t left = nf.num_waiters();
    if (left != 0) {
      failf("round %d (mode %d): all %zu threads reported a wakeup but the "
            "notifier still reports %zu committed waiter(s)", r, mode, N, left);
    }

    completed = r;
  }

  {
    std::lock_guard<std::mutex> lk(g_mtx);
    g_stop.store(true, std::memory_order_relaxed);
  }
  g_cv.notify_all();
  for (auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "OK: %d rounds completed with %zu threads, no lost or "
                       "spurious wakeups detected\n", completed, N);
  return 0;
}

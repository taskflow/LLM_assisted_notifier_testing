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
// Per round:
//   1) every worker enters the two-phase wait protocol and *commits*
//      (the wait predicate is false by construction, so nobody cancels);
//      the main thread waits until num_waiters() == N, i.e. every worker is a
//      committed, parked waiter -- no worker is left in the pre-wait stage.
//   2) the main thread notifies exactly k waiters (k notify_one() calls, or a
//      single notify_all() when k == N).
//   3) the main thread waits (with a timeout) for exactly k wakeups.  A lost
//      wakeup manifests as the counter never reaching k -> timeout -> fail().
//      A stray wakeup manifests as the counter exceeding k -> fail().
//   4) the remaining N-k parked waiters are released with notify_all() (again
//      with a timeout) so the round can be repeated.
//
// All waiting is bounded, so the test can never hang; the whole run is bounded
// well below 25 seconds.
// ---------------------------------------------------------------------------

#include <cstdint>

namespace {

using Clock = std::chrono::steady_clock;

tf::NonblockingNotifier*        g_notifier = nullptr;
std::vector<std::atomic<int>>*  g_wake     = nullptr;   // per-thread wake count
std::atomic<uint64_t>           g_gen{0};               // round ticket
std::atomic<bool>               g_stop{false};
std::atomic<int>                g_woken{0};             // wakeups this round
std::atomic<int>                g_done{0};              // workers finished round

void waiter_main(size_t wid) {
  uint64_t my_gen = 0;
  for (;;) {
    // ---- wait for the next round (or shutdown) --------------------------
    for (;;) {
      if (g_stop.load(std::memory_order_acquire)) {
        return;
      }
      uint64_t g = g_gen.load(std::memory_order_acquire);
      if (g != my_gen) { my_gen = g; break; }
      std::this_thread::yield();
    }

    // ---- two-phase wait; the predicate is always false in this round ----
    g_notifier->prepare_wait(wid);
    // (re-check of the predicate would go here; it is false by construction)
    g_notifier->commit_wait(wid);      // becomes a committed waiter and parks

    // ---- woken ----------------------------------------------------------
    (*g_wake)[wid].fetch_add(1, std::memory_order_relaxed);
    g_woken.fetch_add(1, std::memory_order_acq_rel);
    g_done.fetch_add(1, std::memory_order_release);
  }
}

template <typename F>
bool poll_until(F&& f, std::chrono::milliseconds timeout) {
  const auto deadline = Clock::now() + timeout;
  unsigned spins = 0;
  while (!f()) {
    if (Clock::now() > deadline) {
      return false;
    }
    if (++spins < 128u) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  return true;
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  unsigned un = hw < 4u ? 4u : (hw > 8u ? 8u : hw);
  const int N = static_cast<int>(un);

  tf::NonblockingNotifier notifier(static_cast<size_t>(N));
  std::vector<std::atomic<int>> wake(static_cast<size_t>(N));

  g_notifier = &notifier;
  g_wake     = &wake;

  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(N));
  for (int i = 0; i < N; ++i) {
    workers.emplace_back(waiter_main, static_cast<size_t>(i));
  }

  const auto t0        = Clock::now();
  const auto budget    = std::chrono::seconds(6);        // stop starting rounds
  const auto kTimeout  = std::chrono::milliseconds(4000);// deadlock detector

  uint64_t rng   = 0x9E3779B97F4A7C15ull;
  int      round = 0;

  while (Clock::now() - t0 < budget && round < 200000) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    // ---- reset round bookkeeping ---------------------------------------
    for (int i = 0; i < N; ++i) {
      wake[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
    }
    g_woken.store(0, std::memory_order_relaxed);
    g_done.store(0, std::memory_order_relaxed);

    // ---- release the workers into the wait protocol ---------------------
    g_gen.fetch_add(1, std::memory_order_release);

    // ---- (1) force every thread into the COMMITTED waiter state ---------
    if (!poll_until([&]{ return notifier.num_waiters() == static_cast<size_t>(N); },
                    kTimeout)) {
      fail("timeout: not all threads reached the committed waiter state "
           "(hang or lost progress inside commit_wait)");
    }

    // nobody may have returned from commit_wait: no notification was issued
    if (g_woken.load(std::memory_order_acquire) != 0) {
      fail("a thread returned from commit_wait before any notification");
    }

    // ---- choose how many waiters to notify ------------------------------
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    int  k        = 1;
    bool use_all  = false;
    switch (round & 3) {
      case 0: k = 1; break;                                       // notify_one
      case 1: k = N; use_all = true; break;                       // notify_all
      case 2: k = 1 + static_cast<int>(rng % static_cast<uint64_t>(N)); break;
      default: k = (N / 2) > 0 ? (N / 2) : 1; break;
    }

    if (use_all) {
      notifier.notify_all();
    }
    else {
      for (int i = 0; i < k; ++i) {
        notifier.notify_one();
      }
    }

    // ---- (2)+(3) exactly k threads must wake up, within the timeout -----
    if (!poll_until([&]{ return g_woken.load(std::memory_order_acquire) >= k; },
                    kTimeout)) {
      std::fprintf(stderr,
                   "  (notified %d, observed %d wakeups, %zu still parked)\n",
                   k, g_woken.load(), notifier.num_waiters());
      fail("lost wakeup: fewer threads woke up than were notified");
    }

    // let any stray wakeup surface, then demand an exact match
    for (int s = 0; s < 50; ++s) std::this_thread::yield();
    std::this_thread::sleep_for(std::chrono::microseconds(100));

    const int observed = g_woken.load(std::memory_order_acquire);
    if (observed != k) {
      std::fprintf(stderr, "  (notified %d, observed %d wakeups)\n", k, observed);
      fail("spurious wakeup: more threads woke up than were notified");
    }
    if (notifier.num_waiters() != static_cast<size_t>(N - k)) {
      std::fprintf(stderr, "  (expected %d committed waiters, got %zu)\n",
                   N - k, notifier.num_waiters());
      fail("unexpected number of committed waiters after notification");
    }

    // ---- (4) release the remaining committed waiters --------------------
    notifier.notify_all();
    {
      const auto deadline = Clock::now() + kTimeout;
      unsigned spins = 0;
      while (g_done.load(std::memory_order_acquire) != N) {
        if (Clock::now() > deadline) {
          std::fprintf(stderr, "  (%d/%d threads finished, %zu still parked)\n",
                       g_done.load(), N, notifier.num_waiters());
          fail("deadlock: remaining committed waiters were never woken by notify_all");
        }
        if ((++spins & 1023u) == 0u) {
          notifier.notify_all();
        }
        std::this_thread::yield();
      }
    }

    if (g_woken.load(std::memory_order_acquire) != N) {
      fail("wrong total number of wakeups at the end of the round");
    }
    for (int i = 0; i < N; ++i) {
      if (wake[static_cast<size_t>(i)].load(std::memory_order_relaxed) != 1) {
        fail("a thread woke up a wrong number of times in one round");
      }
    }
  }

  // ---- shutdown ---------------------------------------------------------
  g_stop.store(true, std::memory_order_release);
  g_gen.fetch_add(1, std::memory_order_release);
  for (auto& t : workers) {
    t.join();
  }

  std::fprintf(stderr, "no bug found after %d rounds (%d threads)\n", round, N);
  return 0;
}

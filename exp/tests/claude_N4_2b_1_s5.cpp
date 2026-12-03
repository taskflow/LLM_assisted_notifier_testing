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
//   phase 1 : every worker thread runs the documented two-phase protocol
//             (prepare_wait -> predicate check -> commit_wait). The predicate
//             is *guaranteed* false during this phase, so every thread must
//             end up as a fully committed (parked) waiter. The main thread
//             busy-waits (with a timeout) until num_waiters() == N, i.e. all
//             threads are in the committed waiter state.
//   phase 2 : the main thread publishes the predicate and then notifies
//             exactly k waiters (notify_one / notify_n / notify_all /
//             k*notify_one). It then asserts that *exactly* k threads return
//             from commit_wait: fewer within the timeout  => lost wakeup /
//             deadlock, more => over-notification. The number of remaining
//             committed waiters is cross-checked with num_waiters().
//   phase 3 : the remaining N-k waiters are released with notify_all and must
//             all wake up within the timeout.
// ---------------------------------------------------------------------------

#include <algorithm>

namespace {

using clk = std::chrono::steady_clock;

constexpr int    PHASE_TIMEOUT_MS = 3000;   // deadlock detection window
constexpr int    MAX_ROUNDS       = 3000;   // bounded number of rounds
constexpr double TIME_BUDGET_S    = 15.0;   // bounded wall clock time

char g_buf[1024];

struct Shared {
  explicit Shared(size_t n) : notifier(n), N(n) {}

  tf::NonblockingNotifier notifier;
  const size_t            N;

  std::atomic<int>  ticket   {0};   // round published by main (1-based)
  std::atomic<int>  publish  {-1};  // wait predicate: "round r may wake"
  std::atomic<int>  woken    {0};   // # threads returned from commit_wait
  std::atomic<int>  cancelled{0};   // # threads that took the cancel path
  std::atomic<bool> stop     {false};
};

inline void relax(unsigned& spins) {
  if(spins++ < 512) {
    std::this_thread::yield();
  }
  else {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

template <typename P>
bool wait_for_pred(P pred, int ms) {
  auto t0 = clk::now();
  unsigned spins = 0;
  while(!pred()) {
    if(clk::now() - t0 > std::chrono::milliseconds(ms)) {
      return false;
    }
    relax(spins);
  }
  return true;
}

void worker(Shared* s, size_t wid) {

  int myround = 0;

  for(;;) {

    // wait for the main thread to open the next round
    unsigned spins = 0;
    while(s->ticket.load(std::memory_order_acquire) != myround + 1) {
      if(s->stop.load(std::memory_order_acquire)) {
        return;
      }
      relax(spins);
    }
    ++myround;

    // pseudo-random stagger so that prepare_wait/commit_wait of the different
    // threads interleave in as many orders as possible across rounds
    unsigned h = static_cast<unsigned>(wid) * 2654435761u +
                 static_cast<unsigned>(myround) * 40503u;
    unsigned d = h & 511u;
    for(unsigned i = 0; i < d; ++i) {
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }
    if(((h >> 9) & 7u) == 0u) {
      std::this_thread::yield();
    }

    // ---- documented two-phase wait protocol -----------------------------
    s->notifier.prepare_wait(wid);
    if(s->publish.load(std::memory_order_seq_cst) == myround) {
      // Cannot happen by construction (main publishes the predicate only
      // after every thread is already a committed waiter), but the branch is
      // kept so that the protocol is followed exactly as documented.
      s->notifier.cancel_wait(wid);
      s->cancelled.fetch_add(1, std::memory_order_relaxed);
    }
    else {
      s->notifier.commit_wait(wid);
    }

    s->woken.fetch_add(1, std::memory_order_seq_cst);
  }
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  size_t N = std::min<size_t>(std::max<size_t>(2u * hc, 4u), 16u);

  Shared s(N);

  std::vector<std::thread> threads;
  threads.reserve(N);
  for(size_t i = 0; i < N; ++i) {
    threads.emplace_back(worker, &s, i);
  }

  auto t0 = clk::now();

  for(int round = 0; round < MAX_ROUNDS; ++round) {

    if(std::chrono::duration<double>(clk::now() - t0).count() > TIME_BUDGET_S) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    s.woken.store(0, std::memory_order_relaxed);
    s.cancelled.store(0, std::memory_order_relaxed);
    s.publish.store(-1, std::memory_order_relaxed);   // predicate = false
    s.ticket.store(round + 1, std::memory_order_release);

    // ---------------- phase 1: force all threads into the committed state --
    if(!wait_for_pred([&]{
          return s.notifier.num_waiters() +
                 static_cast<size_t>(s.cancelled.load(std::memory_order_relaxed)) >= N;
        }, PHASE_TIMEOUT_MS)) {
      std::snprintf(g_buf, sizeof(g_buf),
        "round %d: timeout (%d ms) waiting for all %zu threads to become committed "
        "waiters; only %zu are committed - prepare_wait/commit_wait is stuck",
        round, PHASE_TIMEOUT_MS, N, s.notifier.num_waiters());
      fail(g_buf);
    }

    if(s.cancelled.load(std::memory_order_relaxed) != 0) {
      // Not reachable by construction; stay conservative and do not assert
      // exact wake counts for this round, just release everybody.
      s.publish.store(round + 1, std::memory_order_seq_cst);
      s.notifier.notify_all();
      if(!wait_for_pred([&]{
            return s.woken.load(std::memory_order_acquire) == static_cast<int>(N);
          }, PHASE_TIMEOUT_MS)) {
        std::snprintf(g_buf, sizeof(g_buf),
          "round %d: timeout (%d ms) - notify_all() failed to release all threads "
          "(%d/%zu returned)", round, PHASE_TIMEOUT_MS, s.woken.load(), N);
        fail(g_buf);
      }
      continue;
    }

    if(s.woken.load(std::memory_order_acquire) != 0) {
      std::snprintf(g_buf, sizeof(g_buf),
        "round %d: %d thread(s) returned from commit_wait() before any notification "
        "was issued", round, s.woken.load());
      fail(g_buf);
    }

    // ---------------- phase 2: notify exactly k committed waiters ----------
    int    mode = round % 4;
    size_t k;
    switch(mode) {
      case 0:  k = 1; break;
      case 1:  k = 1 + static_cast<size_t>(round) % (N - 1); break;   // [1, N-1]
      case 2:  k = N; break;
      default: k = 1 + (static_cast<size_t>(round) * 7u) % (N - 1); break;
    }

    // update the predicate *before* inspecting/notifying the waiter state
    s.publish.store(round + 1, std::memory_order_seq_cst);

    switch(mode) {
      case 0:  s.notifier.notify_one(); break;
      case 1:  s.notifier.notify_n(k);  break;
      case 2:  s.notifier.notify_all(); break;
      default: for(size_t i = 0; i < k; ++i) s.notifier.notify_one(); break;
    }

    if(!wait_for_pred([&]{
          int w = s.woken.load(std::memory_order_acquire);
          if(w > static_cast<int>(k)) {
            std::snprintf(g_buf, sizeof(g_buf),
              "round %d (mode %d): %d threads woke up but only %zu of %zu committed "
              "waiters were notified", round, mode, w, k, N);
            fail(g_buf);
          }
          return w == static_cast<int>(k);
        }, PHASE_TIMEOUT_MS)) {
      std::snprintf(g_buf, sizeof(g_buf),
        "round %d (mode %d): LOST WAKEUP / DEADLOCK - notified %zu of %zu committed "
        "waiters but only %d woke up within %d ms (still %zu parked)",
        round, mode, k, N, s.woken.load(), PHASE_TIMEOUT_MS, s.notifier.num_waiters());
      fail(g_buf);
    }

    // give any erroneous extra wakeup a chance to show up
    std::this_thread::sleep_for(std::chrono::milliseconds(1));

    if(s.woken.load(std::memory_order_acquire) != static_cast<int>(k)) {
      std::snprintf(g_buf, sizeof(g_buf),
        "round %d (mode %d): over-notification - %d threads woke up, expected exactly %zu",
        round, mode, s.woken.load(), k);
      fail(g_buf);
    }

    size_t remaining = s.notifier.num_waiters();
    if(remaining != N - k) {
      std::snprintf(g_buf, sizeof(g_buf),
        "round %d (mode %d): %zu committed waiters remain, expected exactly %zu "
        "(N=%zu, notified=%zu)", round, mode, remaining, N - k, N, k);
      fail(g_buf);
    }

    // ---------------- phase 3: release the remaining waiters ---------------
    if(k < N) {
      s.notifier.notify_all();
      if(!wait_for_pred([&]{
            return s.woken.load(std::memory_order_acquire) == static_cast<int>(N);
          }, PHASE_TIMEOUT_MS)) {
        std::snprintf(g_buf, sizeof(g_buf),
          "round %d (mode %d): LOST WAKEUP / DEADLOCK - notify_all() did not wake the "
          "remaining %zu waiters (%d/%zu returned within %d ms, %zu still parked)",
          round, mode, N - k, s.woken.load(), N, PHASE_TIMEOUT_MS,
          s.notifier.num_waiters());
        fail(g_buf);
      }
    }
  }

  s.stop.store(true, std::memory_order_release);
  for(auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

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
// Every round consists of two phases:
//
//   Phase A (deterministic, "committed waiter" phase)
//     * all worker threads run prepare_wait() + commit_wait() and park;
//     * the main thread waits (with a timeout) until num_waiters() == NT, i.e.
//       every thread is a *committed* waiter, before any notification is sent;
//     * the main thread then issues exactly one notification of a known kind
//       and asserts that *exactly* the expected number of threads wake up
//       (notify_one()/notify_n(1) must wake exactly one, notify_all() must
//       wake all of them).  Any wakeup that is swallowed shows up as a
//       timeout; any extra wakeup shows up as a count mismatch.
//
//   Phase B (racy phase)
//     * the workers run the canonical two-phase wait loop while the main
//       thread sets the predicate and calls notify_all() at a varying delay,
//       so that the notification can land in *any* window (before
//       prepare_wait, between prepare_wait and commit_wait, or after the
//       waiter has parked).  A lost wakeup here parks a thread forever, which
//       the timeout turns into a reported failure instead of a hang.
//
// Everything is bounded by timeouts and by a global time budget so the test
// can never run into the harness' kill limit.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace {

using clk = std::chrono::steady_clock;

// Poll 'pred' until it becomes true or the timeout expires.
template <typename Pred>
bool wait_for(Pred pred, std::chrono::milliseconds tmo) {
  const auto deadline = clk::now() + tmo;
  unsigned spins = 0;
  for (;;) {
    if (pred()) return true;
    if (clk::now() >= deadline) return pred();   // one last chance
    if (++spins < 128) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

inline void backoff(unsigned& spins) {
  if (++spins < 256) std::this_thread::yield();
  else std::this_thread::sleep_for(std::chrono::microseconds(50));
}

char g_msg[512];

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  const unsigned NT = (hw < 4u) ? 4u : ((hw > 12u) ? 12u : hw);

  tf::NonblockingNotifier notifier(NT);

  std::atomic<uint64_t> start_round{0};   // main -> workers: begin round r
  std::atomic<uint64_t> phaseB{0};        // main -> workers: begin phase B of round r
  std::atomic<uint64_t> predA{0};         // phase A predicate (>= r means "true")
  std::atomic<uint64_t> predB{0};         // phase B predicate (>= r means "true")
  std::atomic<unsigned> wokenA{0};        // # threads that returned from the phase A wait
  std::atomic<unsigned> doneB{0};         // # threads that finished phase B
  std::atomic<bool>     stop{false};

  std::vector<std::thread> threads;
  threads.reserve(NT);

  for (unsigned t = 0; t < NT; ++t) {
    threads.emplace_back([&, wid = static_cast<size_t>(t)] {
      for (uint64_t r = 1; ; ++r) {

        // --- wait for the start of round r -------------------------------
        unsigned spins = 0;
        while (start_round.load(std::memory_order_acquire) < r) {
          if (stop.load(std::memory_order_acquire)) return;
          backoff(spins);
        }
        if (stop.load(std::memory_order_acquire)) return;

        // --- phase A: become a committed waiter --------------------------
        notifier.prepare_wait(wid);
        if (predA.load(std::memory_order_seq_cst) >= r) {
          notifier.cancel_wait(wid);          // (never taken in practice)
        }
        else {
          notifier.commit_wait(wid);          // park here until notified
        }
        wokenA.fetch_add(1, std::memory_order_release);

        // --- gate: do not touch the notifier until main says so ----------
        spins = 0;
        while (phaseB.load(std::memory_order_acquire) < r) {
          backoff(spins);
        }

        // --- phase B: canonical racy wait loop ---------------------------
        while (predB.load(std::memory_order_seq_cst) < r) {
          notifier.prepare_wait(wid);
          if (predB.load(std::memory_order_seq_cst) >= r) {
            notifier.cancel_wait(wid);
            break;
          }
          notifier.commit_wait(wid);
        }
        doneB.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto     t0      = clk::now();
  const auto     budget  = std::chrono::seconds(15);
  const auto     TMO     = std::chrono::milliseconds(5000);
  const uint64_t ROUNDS  = 1500;

  for (uint64_t r = 1; r <= ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %llu\n", static_cast<unsigned long long>(r));

    wokenA.store(0, std::memory_order_relaxed);
    doneB.store(0, std::memory_order_relaxed);

    start_round.store(r, std::memory_order_release);

    // ---------------------------------------------------------------------
    // 1) force *all* threads into the committed waiter state
    // ---------------------------------------------------------------------
    if (!wait_for([&] { return notifier.num_waiters() == NT; }, TMO)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: only %zu of %u threads reached the committed waiter state "
        "within the timeout (deadlock in prepare_wait/commit_wait)",
        (unsigned long long)r, notifier.num_waiters(), NT);
      fail(g_msg);
    }
    if (wokenA.load(std::memory_order_acquire) != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: %u thread(s) left the wait before any notification was sent",
        (unsigned long long)r, wokenA.load(std::memory_order_acquire));
      fail(g_msg);
    }

    // ---------------------------------------------------------------------
    // 2) publish the predicate and issue exactly one notification
    // ---------------------------------------------------------------------
    predA.store(r, std::memory_order_seq_cst);

    unsigned expected_first = NT;
    const char* kind = "notify_all";
    switch (r % 3) {
      case 0:  notifier.notify_all();  expected_first = NT; kind = "notify_all";  break;
      case 1:  notifier.notify_one();  expected_first = 1;  kind = "notify_one";  break;
      default: notifier.notify_n(1);   expected_first = 1;  kind = "notify_n(1)"; break;
    }

    if (expected_first == 1) {
      // exactly one thread must wake up
      if (!wait_for([&] { return wokenA.load(std::memory_order_acquire) >= 1u; }, TMO)) {
        std::snprintf(g_msg, sizeof(g_msg),
          "round %llu: LOST WAKEUP - %s woke no committed waiter (%u were parked)",
          (unsigned long long)r, kind, NT);
        fail(g_msg);
      }
      std::this_thread::sleep_for(std::chrono::microseconds(500));
      const unsigned w = wokenA.load(std::memory_order_acquire);
      if (w != 1u) {
        std::snprintf(g_msg, sizeof(g_msg),
          "round %llu: %s woke %u threads, expected exactly 1",
          (unsigned long long)r, kind, w);
        fail(g_msg);
      }
      const size_t remaining = notifier.num_waiters();
      if (remaining != static_cast<size_t>(NT - 1)) {
        std::snprintf(g_msg, sizeof(g_msg),
          "round %llu: after %s there are %zu committed waiters, expected %u",
          (unsigned long long)r, kind, remaining, NT - 1);
        fail(g_msg);
      }
      // release the rest
      notifier.notify_all();
    }

    if (!wait_for([&] { return wokenA.load(std::memory_order_acquire) == NT; }, TMO)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: LOST WAKEUP - only %u of %u committed waiters woke up after "
        "%s + notify_all (still %zu parked)",
        (unsigned long long)r, wokenA.load(std::memory_order_acquire), NT, kind,
        notifier.num_waiters());
      fail(g_msg);
    }
    {
      const unsigned w = wokenA.load(std::memory_order_acquire);
      if (w != NT) {
        std::snprintf(g_msg, sizeof(g_msg),
          "round %llu: %u threads woke up, expected exactly %u",
          (unsigned long long)r, w, NT);
        fail(g_msg);
      }
    }
    if (notifier.num_waiters() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: %zu waiter(s) still marked as committed after every thread woke up",
        (unsigned long long)r, notifier.num_waiters());
      fail(g_msg);
    }

    // ---------------------------------------------------------------------
    // 3) racy phase: notification may land in any window of the protocol
    // ---------------------------------------------------------------------
    phaseB.store(r, std::memory_order_release);

    const unsigned d = static_cast<unsigned>(r % 7);
    for (unsigned i = 0; i < d; ++i) std::this_thread::yield();
    if ((r % 11) == 0) std::this_thread::sleep_for(std::chrono::microseconds(50));

    predB.store(r, std::memory_order_seq_cst);
    notifier.notify_all();

    if (!wait_for([&] { return doneB.load(std::memory_order_acquire) == NT; }, TMO)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: LOST WAKEUP (racy phase) - only %u of %u threads observed the "
        "predicate after notify_all; %zu still parked",
        (unsigned long long)r, doneB.load(std::memory_order_acquire), NT,
        notifier.num_waiters());
      fail(g_msg);
    }

    if (clk::now() - t0 > budget) {
      std::fprintf(stderr, "time budget reached after round %llu\n",
                   static_cast<unsigned long long>(r));
      break;
    }
  }

  stop.store(true, std::memory_order_release);
  start_round.fetch_add(1, std::memory_order_release);
  for (auto& th : threads) th.join();

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

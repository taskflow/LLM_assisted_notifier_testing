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
//   Phase A (deterministic, exact):
//     - all NT threads are pushed through prepare_wait() -> commit_wait()
//     - main busy-waits (with timeout) until num_waiters() == NT, i.e. every
//       thread is a *committed* waiter parked on its own atomic
//     - only then the predicate is published and exactly one notification
//       primitive is invoked
//     - the number of threads that return from commit_wait() must equal the
//       expected number EXACTLY (no more, no fewer), and the number of still
//       committed waiters must equal NT - expected
//     - the rest is released with notify_all(); failing to release them is a
//       lost wakeup
//
//   Phase B (racy):
//     - all threads re-enter the protocol while main stores the predicate and
//       calls notify_all() exactly once.  Per the update-then-check protocol,
//       every thread must either observe the predicate (cancel_wait) or be
//       notified (commit_wait returns).  A single thread left parked or
//       spinning is a lost wakeup / epoch-ticket deadlock.
//
//   Every wait in main is bounded; a timeout is reported through fail().
// ---------------------------------------------------------------------------

namespace {

using Clock = std::chrono::steady_clock;

constexpr int NT     = 8;    // number of waiter threads
constexpr int ROUNDS = 400;  // maximum number of rounds

constexpr std::chrono::milliseconds T_COMMIT{4000};  // deadlock detection
constexpr std::chrono::milliseconds T_WAKE  {4000};  // deadlock detection
constexpr std::chrono::milliseconds T_SETTLE{  10};  // "no extra wakeups" window
constexpr std::chrono::seconds      T_BUDGET{  12};  // overall time budget

char g_msg[512];

template <typename... Args>
[[noreturn]] void failf(const char* fmt, Args... args) {
  std::snprintf(g_msg, sizeof(g_msg), fmt, args...);
  fail(g_msg);
}

// deliberately leaked so that ~NonblockingNotifier() is never run on a
// half-broken state after we exit through fail()
tf::NonblockingNotifier* g_nf = nullptr;

std::atomic<uint64_t> g_roundA{0};        // start signal for phase A of round r
std::atomic<uint64_t> g_roundB{0};        // start signal for phase B of round r
std::atomic<uint64_t> g_last_round{ROUNDS};
std::atomic<int>      g_predA{0};         // phase-A predicate
std::atomic<int>      g_predB{0};         // phase-B predicate
std::atomic<int>      g_wokeA{0};         // threads that left the phase-A wait
std::atomic<int>      g_doneB{0};         // threads that left the phase-B wait
std::atomic<int>      g_badA{0};          // phase-A predicate seen too early

void spin_a_bit(int n) {
  volatile int x = 0;
  for (int i = 0; i < n; ++i) { x = x + 1; }
}

template <typename F>
bool spin_until(F&& f, std::chrono::milliseconds limit) {
  const auto deadline = Clock::now() + limit;
  while (!f()) {
    if (Clock::now() > deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

void worker(int wid) {
  const size_t id = static_cast<size_t>(wid);
  for (uint64_t r = 1; ; ++r) {

    // wait for the round to open (or for shutdown)
    for (;;) {
      if (r > g_last_round.load(std::memory_order_acquire)) {
        return;
      }
      if (g_roundA.load(std::memory_order_acquire) >= r) {
        break;
      }
      std::this_thread::yield();
    }

    // ------------------- phase A: become a committed waiter -------------------
    g_nf->prepare_wait(id);
    if (g_predA.load(std::memory_order_seq_cst) != 0) {
      // main only sets predA after everyone is committed, so this is impossible
      g_nf->cancel_wait(id);
      g_badA.fetch_add(1, std::memory_order_relaxed);
    }
    else {
      g_nf->commit_wait(id);
    }
    g_wokeA.fetch_add(1, std::memory_order_acq_rel);

    // ------------------------- phase B: racy protocol ------------------------
    while (g_roundB.load(std::memory_order_acquire) < r) {
      std::this_thread::yield();
    }
    spin_a_bit((wid * 61 + static_cast<int>(r) * 13) % 211);

    g_nf->prepare_wait(id);
    if (g_predB.load(std::memory_order_seq_cst) != 0) {
      g_nf->cancel_wait(id);
    }
    else {
      g_nf->commit_wait(id);
    }
    g_doneB.fetch_add(1, std::memory_order_acq_rel);
  }
}

} // namespace

int main() {

  g_nf = new tf::NonblockingNotifier(static_cast<size_t>(NT));  // intentionally leaked

  std::vector<std::thread> threads;
  threads.reserve(NT);

  const auto t0 = Clock::now();
  for (int i = 0; i < NT; ++i) {
    threads.emplace_back(worker, i);
  }

  for (uint64_t r = 1; r <= static_cast<uint64_t>(ROUNDS); ++r) {

    std::fprintf(stderr, "ROUND %llu\n", static_cast<unsigned long long>(r));

    if (g_nf->num_waiters() != 0) {
      failf("round %llu: %zu waiter(s) still parked before the round started",
            static_cast<unsigned long long>(r), g_nf->num_waiters());
    }

    g_predA.store(0, std::memory_order_relaxed);
    g_predB.store(0, std::memory_order_relaxed);
    g_wokeA.store(0, std::memory_order_relaxed);
    g_doneB.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    g_roundA.store(r, std::memory_order_release);

    // ---- (1) force every thread into the committed waiter state ------------
    if (!spin_until([]{ return g_nf->num_waiters() == static_cast<size_t>(NT); },
                    T_COMMIT)) {
      const int woke = g_wokeA.load(std::memory_order_acquire);
      if (woke != 0) {
        failf("round %llu: %d thread(s) returned from commit_wait() although nothing "
              "had been notified (spurious/bogus wakeup); committed waiters = %zu of %d",
              static_cast<unsigned long long>(r), woke, g_nf->num_waiters(), NT);
      }
      failf("round %llu: timeout after %lld ms: only %zu of %d threads reached the "
            "committed waiter state (hang inside prepare_wait()/commit_wait())",
            static_cast<unsigned long long>(r),
            static_cast<long long>(T_COMMIT.count()), g_nf->num_waiters(), NT);
    }

    if (g_wokeA.load(std::memory_order_acquire) != 0) {
      failf("round %llu: a thread left commit_wait() before any notification",
            static_cast<unsigned long long>(r));
    }

    // ---- (2) publish the predicate and notify -----------------------------
    int         expected = 0;
    const char* what     = "";
    switch (r % 5) {
      case 0:  expected = 1;                                     what = "notify_one()";           break;
      case 1:  expected = 1 + static_cast<int>(r % (NT - 1));    what = "notify_n(k), 1<=k<NT";   break;
      case 2:  expected = NT;                                    what = "notify_all()";           break;
      case 3:  expected = 1 + static_cast<int>(r % NT);          what = "repeated notify_one()";  break;
      default: expected = NT;                                    what = "notify_n(NT)";           break;
    }

    g_predA.store(1, std::memory_order_seq_cst);

    switch (r % 5) {
      case 0:  g_nf->notify_one(); break;
      case 1:  g_nf->notify_n(static_cast<size_t>(expected)); break;
      case 2:  g_nf->notify_all(); break;
      case 3:  for (int i = 0; i < expected; ++i) { g_nf->notify_one(); } break;
      default: g_nf->notify_n(static_cast<size_t>(NT)); break;
    }

    // ---- (3) exactly `expected` threads must wake up ----------------------
    if (!spin_until([&]{ return g_wokeA.load(std::memory_order_acquire) >= expected; },
                    T_WAKE)) {
      failf("round %llu: LOST WAKEUP: %s should have woken %d committed waiter(s) but "
            "only %d woke within %lld ms (%zu still parked)",
            static_cast<unsigned long long>(r), what, expected,
            g_wokeA.load(std::memory_order_acquire),
            static_cast<long long>(T_WAKE.count()), g_nf->num_waiters());
    }

    std::this_thread::sleep_for(T_SETTLE);

    const int woke = g_wokeA.load(std::memory_order_acquire);
    if (woke != expected) {
      failf("round %llu: %s woke %d thread(s) but exactly %d were expected",
            static_cast<unsigned long long>(r), what, woke, expected);
    }
    const size_t remaining = g_nf->num_waiters();
    if (remaining != static_cast<size_t>(NT - expected)) {
      failf("round %llu: after %s there are %zu committed waiter(s) but %d were expected",
            static_cast<unsigned long long>(r), what, remaining, NT - expected);
    }

    // ---- (4) release the remaining waiters -------------------------------
    g_nf->notify_all();
    if (!spin_until([]{ return g_wokeA.load(std::memory_order_acquire) == NT; }, T_WAKE)) {
      failf("round %llu: LOST WAKEUP: notify_all() failed to release all waiters "
            "(%d of %d awake, %zu still parked)",
            static_cast<unsigned long long>(r),
            g_wokeA.load(std::memory_order_acquire), NT, g_nf->num_waiters());
    }

    // ---- (5) racy phase: predicate + single notify_all() ------------------
    g_roundB.store(r, std::memory_order_release);
    switch (r % 3) {
      case 0:  break;                                  // notify immediately
      case 1:  std::this_thread::yield(); break;        // notify almost immediately
      default: spin_a_bit(4000); break;                 // notify a bit later
    }
    g_predB.store(1, std::memory_order_seq_cst);
    g_nf->notify_all();

    if (!spin_until([]{ return g_doneB.load(std::memory_order_acquire) == NT; }, T_WAKE)) {
      failf("round %llu: LOST WAKEUP (racy phase): only %d of %d threads returned from "
            "the wait protocol within %lld ms after predicate+notify_all() "
            "(%zu still parked)",
            static_cast<unsigned long long>(r),
            g_doneB.load(std::memory_order_acquire), NT,
            static_cast<long long>(T_WAKE.count()), g_nf->num_waiters());
    }

    if (g_badA.load(std::memory_order_acquire) != 0) {
      failf("round %llu: phase-A predicate observed before it was published "
            "(state corruption)", static_cast<unsigned long long>(r));
    }
    if (g_nf->num_waiters() != 0) {
      failf("round %llu: %zu waiter(s) still parked at the end of the round",
            static_cast<unsigned long long>(r), g_nf->num_waiters());
    }

    if (Clock::now() - t0 > T_BUDGET) {
      g_last_round.store(r, std::memory_order_release);
      break;
    }
  }

  // shut the workers down (all of them are between rounds at this point)
  g_last_round.store(0, std::memory_order_release);
  for (auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

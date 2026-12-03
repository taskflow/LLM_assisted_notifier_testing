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
// Each round has two phases:
//
//  Phase 1 (deterministic, exact-count check)
//    * every worker enters the two-phase wait protocol
//      (prepare_wait -> commit_wait) with a predicate that is *always* false,
//    * the main thread does not notify anything until num_waiters() == N,
//      i.e. until ALL workers are fully committed (parked) waiters,
//    * the main thread then wakes exactly k of them with
//      notify_one()/notify_n(k)/notify_all() and asserts that exactly k
//      workers return from commit_wait() (timeout => lost wakeup / deadlock,
//      surplus => over-notification),
//    * finally notify_all() must release the remaining N-k waiters.
//
//  Phase 2 (racy producer/consumer)
//    * the main thread publishes tasks and calls notify_one() for each of
//      them while workers concurrently run the canonical
//      prepare_wait / recheck / (cancel_wait|commit_wait) loop.  A lost
//      wakeup shows up as tasks that are never consumed (detected by
//      timeout).  Shutdown uses repeated notify_all() and must drain all
//      waiters.
//
// All waits are bounded; any detected hang is reported through fail().
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

// Bounded polling helper: returns false on timeout.
template <typename P>
bool poll(P pred, std::chrono::milliseconds timeout) {
  const auto deadline = clk::now() + timeout;
  unsigned spins = 0;
  while (!pred()) {
    if (clk::now() > deadline) {
      return false;
    }
    if (++spins < 128) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
  return true;
}

struct Shared {
  tf::NonblockingNotifier* nf {nullptr};
  size_t N {0};

  // round control
  std::atomic<size_t> go     {0};   // start of phase 1 of round r
  std::atomic<size_t> phase2 {0};   // start of phase 2 of round r
  std::atomic<size_t> quit   {0};   // end of phase 2 of round r
  std::atomic<bool>   stop   {false};

  // phase 1 bookkeeping
  std::atomic<size_t> woken  {0};

  // phase 2 bookkeeping
  std::atomic<int>    avail    {0};
  std::atomic<size_t> consumed {0};
  std::atomic<size_t> exited   {0};
};

bool try_take(std::atomic<int>& avail) {
  int t = avail.load();
  while (t > 0) {
    if (avail.compare_exchange_weak(t, t - 1)) {
      return true;
    }
  }
  return false;
}

// light-weight wait used by workers (never used to detect bugs, only to
// synchronize rounds; the main thread owns all timeouts)
template <typename P>
bool worker_wait(Shared& S, P pred) {
  unsigned spins = 0;
  while (!pred()) {
    if (S.stop.load()) {
      return false;
    }
    if (++spins < 64) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  return true;
}

void worker(Shared* Sp, size_t wid) {

  Shared& S = *Sp;

  for (size_t r = 1; ; ++r) {

    // --- wait for the beginning of round r -------------------------------
    if (!worker_wait(S, [&]{ return S.go.load() >= r; })) {
      return;
    }
    if (S.stop.load()) {
      return;
    }

    // --- phase 1: unconditionally become a committed waiter --------------
    // The "predicate" is false by construction: the main thread issues no
    // notification before every worker is a committed waiter.
    S.nf->prepare_wait(wid);
    S.nf->commit_wait(wid);
    S.woken.fetch_add(1);

    // --- phase 2: racy consumer loop ------------------------------------
    if (!worker_wait(S, [&]{ return S.phase2.load() >= r; })) {
      return;
    }

    for (;;) {
      if (try_take(S.avail)) {
        S.consumed.fetch_add(1);
        continue;
      }
      if (S.quit.load() >= r) {
        break;
      }
      S.nf->prepare_wait(wid);
      if (S.avail.load() > 0 || S.quit.load() >= r) {
        S.nf->cancel_wait(wid);
        continue;
      }
      S.nf->commit_wait(wid);
    }

    S.exited.fetch_add(1);
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  size_t N = (hw == 0) ? 4u : static_cast<size_t>(hw);
  if (N < 4)  N = 4;
  if (N > 16) N = 16;

  // Both objects are intentionally leaked: fail() calls std::exit() while
  // other threads may still be parked, and we must not run the notifier's
  // destructor (which asserts an empty waiting set) in that situation.
  Shared* Sp = new Shared();
  Shared& S  = *Sp;
  S.N  = N;
  S.nf = new tf::NonblockingNotifier(N);

  std::vector<std::thread> ts;
  ts.reserve(N);
  for (size_t i = 0; i < N; ++i) {
    ts.emplace_back(worker, Sp, i);
  }

  const auto t0        = clk::now();
  const auto budget    = std::chrono::seconds(15);
  const auto tmo       = std::chrono::milliseconds(4000);
  const size_t kRounds = 1000;
  const int    M       = 64;      // tasks produced in phase 2

  uint64_t rng = 88172645463325252ull;
  volatile unsigned sink = 0;

  size_t last_round = 0;

  for (size_t r = 1; r <= kRounds; ++r) {

    if (clk::now() - t0 > budget) {
      break;
    }
    last_round = r;
    std::fprintf(stderr, "ROUND %zu\n", r);

    // pick how many waiters to wake and which API to use
    size_t k = 0;
    const int mode = static_cast<int>(r % 5);
    switch (mode) {
      case 0: k = 1;     break;   // notify_one()
      case 1: k = 1;     break;   // notify_n(1)
      case 2: k = N / 2; break;   // notify_n(N/2)
      case 3: k = N - 1; break;   // notify_n(N-1)
      default: k = N;    break;   // notify_all()
    }

    // reset per-round state, then release the workers
    S.woken.store(0);
    S.exited.store(0);
    S.consumed.store(0);
    S.avail.store(0);
    S.go.store(r);

    // -------- 1) force every worker into the committed waiter state -----
    if (!poll([&]{ return S.nf->num_waiters() == N; }, tmo)) {
      std::fprintf(stderr,
        "committed waiters = %zu (expected %zu)\n", S.nf->num_waiters(), N);
      fail("timeout: workers never reached the committed waiter state "
           "(commit_wait() failed to make progress)");
    }

    if (S.woken.load() != 0) {
      fail("a worker returned from commit_wait() before any notification "
           "was issued (spurious wakeup)");
    }

    // -------- 2) notify exactly k of them ------------------------------
    switch (mode) {
      case 0: S.nf->notify_one();  break;
      case 1: S.nf->notify_n(1);   break;
      case 2: S.nf->notify_n(N/2); break;
      case 3: S.nf->notify_n(N-1); break;
      default: S.nf->notify_all(); break;
    }

    // -------- 3) exactly k workers must wake up ------------------------
    if (!poll([&]{ return S.woken.load() >= k; }, tmo)) {
      std::fprintf(stderr, "woken = %zu (expected %zu) of %zu waiters\n",
                   S.woken.load(), k, N);
      fail("lost wakeup: fewer waiters woke up than were notified");
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(2));

    if (S.woken.load() != k) {
      std::fprintf(stderr, "woken = %zu (expected exactly %zu)\n",
                   S.woken.load(), k);
      fail("over-notification: more waiters woke up than were notified");
    }
    if (S.nf->num_waiters() != N - k) {
      std::fprintf(stderr, "committed waiters = %zu (expected %zu)\n",
                   S.nf->num_waiters(), N - k);
      fail("inconsistent waiting set after a partial notification");
    }

    // -------- 4) release the rest --------------------------------------
    S.nf->notify_all();
    if (!poll([&]{ return S.woken.load() >= N; }, tmo)) {
      std::fprintf(stderr, "woken = %zu (expected %zu)\n", S.woken.load(), N);
      fail("lost wakeup: notify_all() did not release all committed waiters");
    }
    if (S.woken.load() != N) {
      fail("more wakeups than waiters after notify_all()");
    }

    // -------- 5) racy phase: producer + notify_one() -------------------
    S.phase2.store(r);

    for (int i = 0; i < M; ++i) {
      S.avail.fetch_add(1);           // publish the predicate first
      S.nf->notify_one();             // ... then notify
      rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
      const unsigned d = static_cast<unsigned>(rng & 0x3F);
      for (unsigned j = 0; j < d; ++j) {
        sink = sink + 1;              // tiny jitter to vary interleavings
      }
    }

    if (!poll([&]{ return S.consumed.load() >= static_cast<size_t>(M); }, tmo)) {
      std::fprintf(stderr, "consumed = %zu of %d, avail = %d\n",
                   S.consumed.load(), M, S.avail.load());
      fail("lost wakeup under racy notify_one(): published tasks were never "
           "consumed (waiters stuck in commit_wait)");
    }
    if (S.consumed.load() != static_cast<size_t>(M)) {
      fail("more tasks consumed than produced");
    }

    // -------- 6) drain: repeated notify_all() must wake everybody ------
    S.quit.store(r);
    const auto sd = clk::now();
    while (S.exited.load() < N) {
      S.nf->notify_all();
      if (clk::now() - sd > tmo) {
        std::fprintf(stderr, "exited = %zu of %zu\n", S.exited.load(), N);
        fail("lost wakeup: waiters did not leave the waiting set despite "
             "repeated notify_all()");
      }
      std::this_thread::yield();
    }
  }

  // shut the workers down (they are all sitting at the round barrier)
  S.stop.store(true);
  S.go.store(kRounds + 1000);
  S.phase2.store(kRounds + 1000);
  S.quit.store(kRounds + 1000);
  S.nf->notify_all();

  for (auto& t : ts) {
    t.join();
  }

  std::fprintf(stderr, "completed %zu rounds with %zu waiters, no bug found\n",
               last_round, N);
  return 0;
}

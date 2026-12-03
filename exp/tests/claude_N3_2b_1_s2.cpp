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
// Lost-wakeup stress test for tf::NonblockingNotifier.
//
// Every round has two phases:
//
//   Phase A (deterministic, the main test):
//     All worker threads go through prepare_wait()/commit_wait() and *park*.
//     The main thread waits (via num_waiters()) until every single thread is a
//     committed, parked waiter -- no notification is issued before that point.
//     Then a known number of wakeups is issued and the test asserts that
//     *exactly* that many threads return from commit_wait(): not fewer (lost
//     wakeup -> detected as a timeout) and not more (spurious wakeup /
//     corrupted waiter stack).
//
//   Phase B (racy, still exact):
//     The threads race into the two-phase wait protocol while the main thread
//     flips the predicate and issues exactly one notify_all().  A correct
//     notifier guarantees that no thread can be lost, so all threads must come
//     back.  Only one notify is issued, so a lost wakeup cannot be masked.
//
// All waits are bounded by a timeout; a timeout is reported through fail().
// ---------------------------------------------------------------------------

#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

std::atomic<bool>     g_stop{false};
std::atomic<uint64_t> g_roundA{0};
std::atomic<uint64_t> g_roundB{0};
std::atomic<int>      g_wokenA{0};
std::atomic<int>      g_doneB{0};
std::atomic<int>      g_predB{0};

tf::NonblockingNotifier* g_nf = nullptr;

// spin/back-off wait for the round counter to reach r; false => test aborted
bool wait_round(std::atomic<uint64_t>& c, uint64_t r) {
  int spins = 0;
  while (c.load(std::memory_order_acquire) < r) {
    if (g_stop.load(std::memory_order_relaxed)) return false;
    if (++spins < 256) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  return true;
}

template <typename Pred>
bool wait_until(Pred p, std::chrono::milliseconds timeout) {
  auto dl = clk::now() + timeout;
  int spins = 0;
  for (;;) {
    if (p()) return true;
    if (clk::now() >= dl) return p();
    if (++spins < 512) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
}

void worker(size_t wid) {

  uint64_t seed = 0x9e3779b97f4a7c15ull * (uint64_t)(wid + 1) + 0x2545F4914F6CDD1Dull;
  volatile unsigned sink = 0;

  for (uint64_t r = 1; ; ++r) {

    // ------------------------- phase A -------------------------------------
    if (!wait_round(g_roundA, r)) return;

    // jitter so that the threads do not enter the protocol in lockstep
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    unsigned j = (unsigned)((seed >> 33) & 0xFFu);
    for (unsigned i = 0; i < j; ++i) sink = sink + 1;
    if (((seed >> 45) & 3u) == 0u) std::this_thread::yield();

    // The predicate is guaranteed false here: the main thread never notifies
    // before every thread is a committed waiter.  So this thread *must* park
    // and it *must* stay parked until it is notified.
    g_nf->prepare_wait(wid);
    g_nf->commit_wait(wid);

    g_wokenA.fetch_add(1, std::memory_order_seq_cst);

    // ------------------------- phase B -------------------------------------
    if (!wait_round(g_roundB, r)) return;

    seed = seed * 6364136223846793005ull + 1442695040888963407ull;
    j = (unsigned)((seed >> 33) & 0x7FFu);
    for (unsigned i = 0; i < j; ++i) sink = sink + 1;

    if (g_predB.load(std::memory_order_seq_cst) == 0) {
      g_nf->prepare_wait(wid);
      if (g_predB.load(std::memory_order_seq_cst) != 0) {
        g_nf->cancel_wait(wid);
      }
      else {
        g_nf->commit_wait(wid);
      }
    }

    g_doneB.fetch_add(1, std::memory_order_seq_cst);
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  int N = (int)hw;
  if (N < 4) N = 4;
  if (N > 8) N = 8;

  tf::NonblockingNotifier nf((size_t)N);
  g_nf = &nf;

  std::vector<std::thread> threads;
  threads.reserve((size_t)N);
  for (int i = 0; i < N; ++i) {
    threads.emplace_back(worker, (size_t)i);
  }

  const auto t0     = clk::now();
  const auto budget = std::chrono::seconds(15);            // stop starting rounds
  const auto tmo    = std::chrono::milliseconds(4000);     // deadlock detection
  const uint64_t MAXR = 5000;

  char buf[512];
  uint64_t done_rounds = 0;

  for (uint64_t r = 1; r <= MAXR; ++r) {

    if (clk::now() - t0 > budget) break;

    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)r);

    // ======================== phase A =======================================
    g_wokenA.store(0, std::memory_order_seq_cst);
    g_roundA.store(r, std::memory_order_release);

    // (1) force *all* threads into the committed (parked) waiter state
    if (!wait_until([&]{ return (int)nf.num_waiters() == N; }, tmo)) {
      std::snprintf(buf, sizeof(buf),
        "round %llu phase A: only %d of %d threads became committed waiters "
        "within %lld ms (returned-from-commit_wait=%d); a thread is stuck in, "
        "or returned early from, the wait protocol",
        (unsigned long long)r, (int)nf.num_waiters(), N,
        (long long)tmo.count(), g_wokenA.load(std::memory_order_seq_cst));
      fail(buf);
    }

    if (g_wokenA.load(std::memory_order_seq_cst) != 0) {
      std::snprintf(buf, sizeof(buf),
        "round %llu phase A: %d thread(s) returned from commit_wait() before "
        "any notification was issued",
        (unsigned long long)r, g_wokenA.load(std::memory_order_seq_cst));
      fail(buf);
    }

    // (2) notify a known number of the committed waiters
    int expected = N;
    const char* what = "notify_all()";
    switch (r & 3u) {
      case 0:
        nf.notify_all();
        expected = N;
        what = "notify_all()";
        break;
      case 1:
        for (int i = 0; i < N; ++i) nf.notify_one();
        expected = N;
        what = "N x notify_one()";
        break;
      case 2: {
        int k = N / 2;
        for (int i = 0; i < k; ++i) nf.notify_one();
        expected = k;
        what = "k x notify_one()";
        break;
      }
      default:
        nf.notify_n((size_t)N);   // >= size() => behaves like notify_all()
        expected = N;
        what = "notify_n(N)";
        break;
    }

    // (3) exactly `expected` threads must wake up
    if (!wait_until([&]{ return g_wokenA.load(std::memory_order_seq_cst) >= expected; }, tmo)) {
      std::snprintf(buf, sizeof(buf),
        "round %llu phase A: LOST WAKEUP after %s - only %d of %d notified "
        "threads woke up within %lld ms (num_waiters=%d)",
        (unsigned long long)r, what, g_wokenA.load(std::memory_order_seq_cst),
        expected, (long long)tmo.count(), (int)nf.num_waiters());
      fail(buf);
    }

    if (expected < N) {
      // let any bogus extra wakeup materialize, then check exactness
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      int w = g_wokenA.load(std::memory_order_seq_cst);
      if (w != expected) {
        std::snprintf(buf, sizeof(buf),
          "round %llu phase A: %d threads woke up but only %d were notified "
          "via %s (spurious wakeup / corrupted waiter stack)",
          (unsigned long long)r, w, expected, what);
        fail(buf);
      }
      int nw = (int)nf.num_waiters();
      if (nw != N - expected) {
        std::snprintf(buf, sizeof(buf),
          "round %llu phase A: num_waiters()==%d but %d waiters should still "
          "be parked after %s",
          (unsigned long long)r, nw, N - expected, what);
        fail(buf);
      }
      // release the remaining waiters
      nf.notify_all();
      if (!wait_until([&]{ return g_wokenA.load(std::memory_order_seq_cst) >= N; }, tmo)) {
        std::snprintf(buf, sizeof(buf),
          "round %llu phase A: LOST WAKEUP - notify_all() released only %d of "
          "the remaining %d parked waiters within %lld ms (num_waiters=%d)",
          (unsigned long long)r,
          g_wokenA.load(std::memory_order_seq_cst) - expected,
          N - expected, (long long)tmo.count(), (int)nf.num_waiters());
        fail(buf);
      }
    }

    int w = g_wokenA.load(std::memory_order_seq_cst);
    if (w != N) {
      std::snprintf(buf, sizeof(buf),
        "round %llu phase A: %d wakeups observed, exactly %d expected",
        (unsigned long long)r, w, N);
      fail(buf);
    }
    if (nf.num_waiters() != 0) {
      std::snprintf(buf, sizeof(buf),
        "round %llu phase A: %d waiter(s) still parked after every thread "
        "reported a wakeup",
        (unsigned long long)r, (int)nf.num_waiters());
      fail(buf);
    }

    // ======================== phase B =======================================
    g_doneB.store(0, std::memory_order_seq_cst);
    g_predB.store(0, std::memory_order_seq_cst);
    g_roundB.store(r, std::memory_order_release);

    // let the threads race into prepare_wait / commit_wait
    std::this_thread::sleep_for(std::chrono::microseconds((r * 37u) % 200u));

    g_predB.store(1, std::memory_order_seq_cst);
    nf.notify_all();          // exactly one notification: nothing may be lost

    if (!wait_until([&]{ return g_doneB.load(std::memory_order_seq_cst) >= N; }, tmo)) {
      std::snprintf(buf, sizeof(buf),
        "round %llu phase B: LOST WAKEUP - only %d of %d threads resumed after "
        "predicate=true followed by a single notify_all() (%lld ms, "
        "num_waiters=%d)",
        (unsigned long long)r, g_doneB.load(std::memory_order_seq_cst), N,
        (long long)tmo.count(), (int)nf.num_waiters());
      fail(buf);
    }
    int db = g_doneB.load(std::memory_order_seq_cst);
    if (db != N) {
      std::snprintf(buf, sizeof(buf),
        "round %llu phase B: %d completions observed, exactly %d expected",
        (unsigned long long)r, db, N);
      fail(buf);
    }
    if (nf.num_waiters() != 0) {
      std::snprintf(buf, sizeof(buf),
        "round %llu phase B: %d waiter(s) still parked after all threads "
        "completed",
        (unsigned long long)r, (int)nf.num_waiters());
      fail(buf);
    }

    done_rounds = r;
  }

  // shut down: every thread is parked on a round counter, not on the notifier
  g_stop.store(true, std::memory_order_relaxed);
  g_roundA.fetch_add(1, std::memory_order_release);
  g_roundB.fetch_add(1, std::memory_order_release);
  for (auto& t : threads) t.join();

  if (nf.num_waiters() != 0) {
    fail("notifier still reports parked waiters after all threads joined");
  }

  std::fprintf(stderr, "OK: %llu rounds with %d threads, no lost wakeup\n",
               (unsigned long long)done_rounds, N);
  return 0;
}

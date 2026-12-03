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
// Two complementary phases are run in every round:
//
//  Phase A ("committed barrier"):
//      A chosen subset of K worker threads calls prepare_wait() and then
//      commit_wait().  The main thread waits until *all* K of them are
//      provably in the committed-waiter state (the internal waiter count is
//      exactly K and every participant signalled that it is about to enter
//      commit_wait), sleeps a little so that they are really parked in the
//      futex, verifies that nobody woke up spuriously, and only then notifies.
//      Afterwards exactly K -- no more, no fewer -- threads must return from
//      commit_wait() within a bounded amount of time.  A lost wakeup shows up
//      as a timeout; an early/spurious wakeup shows up as woke != 0 before the
//      notification.
//
//  Phase B ("Dekker race"):
//      All threads race the canonical predicate protocol against a notifying
//      thread.  With a correct notifier no thread may ever block for good:
//      either it observes the predicate or the notifier observes its waiter
//      count.  A missing fence / wrong ordering between the epoch bump and the
//      futex notification manifests as a thread stuck in commit_wait(), which
//      is detected by the timeout.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>

using clk = std::chrono::steady_clock;
using namespace std::chrono_literals;

static const clk::time_point T_START = clk::now();
static double secs() {
  return std::chrono::duration<double>(clk::now() - T_START).count();
}

// budget: hard stop well before the 25s limit
static constexpr double GLOBAL_DEADLINE   = 16.0;   // seconds of testing
static constexpr auto   COMMIT_TIMEOUT    = 4s;     // waiting for waiters
static constexpr auto   WAKE_TIMEOUT      = 4s;     // waiting for wakeups

static unsigned NT = 4;                             // number of worker threads
static tf::AtomicNotifier* g_nf = nullptr;

static std::atomic<uint64_t> g_gen{0};       // command generation
static std::atomic<int>      g_cmd{0};       // 1 = phase A, 2 = phase B, 3 = stop
static std::atomic<int>      g_part{0};      // #participants in phase A
static std::atomic<int>      g_committed{0}; // #threads about to call commit_wait
static std::atomic<int>      g_woke{0};      // #threads returned from commit_wait
static std::atomic<int>      g_doneA{0};     // #threads finished phase A
static std::atomic<int>      g_readyB{0};    // #threads ready in phase B
static std::atomic<int>      g_doneB{0};     // #threads finished phase B
static std::atomic<int>      g_startB{0};    // phase B start flag
static std::atomic<int>      g_pred{0};      // the user predicate

static inline void relax(unsigned& i) {
  if ((++i & 0x3FFu) == 0u) std::this_thread::yield();
}

static inline void tiny_delay(unsigned n) {
  volatile unsigned x = 0;
  for (unsigned i = 0; i < n; ++i) x = x + 1u;
}

static void worker(size_t idx) {
  uint64_t mygen = 0;
  for (;;) {
    unsigned s = 0;
    while (g_gen.load(std::memory_order_acquire) == mygen) relax(s);
    mygen = g_gen.load(std::memory_order_acquire);

    const int cmd = g_cmd.load(std::memory_order_relaxed);
    if (cmd == 3) return;

    if (cmd == 1) {                                  // ---------- phase A
      const int K = g_part.load(std::memory_order_relaxed);
      if ((int)idx < K) {
        g_nf->prepare_wait(idx);
        // announce that we are entering the committed-waiter state
        g_committed.fetch_add(1, std::memory_order_release);
        g_nf->commit_wait(idx);
        g_woke.fetch_add(1, std::memory_order_release);
      }
      g_doneA.fetch_add(1, std::memory_order_release);
    }
    else {                                           // ---------- phase B
      g_readyB.fetch_add(1, std::memory_order_release);
      unsigned k = 0;
      while (g_startB.load(std::memory_order_acquire) == 0) relax(k);

      // per-thread jitter so that threads land in different spots of the race
      tiny_delay((unsigned)((idx * 13u + (unsigned)mygen * 7u) % 48u));

      if (g_pred.load(std::memory_order_relaxed) == 0) {
        g_nf->prepare_wait(idx);                     // contains a seq_cst fence
        if (g_pred.load(std::memory_order_relaxed) != 0) {
          g_nf->cancel_wait(idx);
        }
        else {
          g_nf->commit_wait(idx);
        }
      }
      g_doneB.fetch_add(1, std::memory_order_release);
    }
  }
}

static void wait_for(std::atomic<int>& counter, int expected,
                     clk::duration timeout, const char* why) {
  const auto deadline = clk::now() + timeout;
  for (;;) {
    if (counter.load(std::memory_order_acquire) == expected) return;
    if (clk::now() > deadline) {
      std::fprintf(stderr, "  (counter=%d expected=%d waiters=%zu)\n",
                   counter.load(std::memory_order_relaxed), expected,
                   g_nf->num_waiters());
      fail(why);
    }
    std::this_thread::sleep_for(100us);
  }
}

int main() {
  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  NT = std::max(4u, std::min(2u * hw, 16u));

  tf::AtomicNotifier nf(NT);
  g_nf = &nf;

  std::vector<std::thread> ts;
  ts.reserve(NT);
  for (size_t i = 0; i < NT; ++i) ts.emplace_back(worker, i);

  const int ROUNDS = 400;
  const int ITERS  = 96;      // phase-B iterations per round

  for (int r = 1; r <= ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    if (secs() > GLOBAL_DEADLINE) break;

    // ------------------------------------------------------------------
    // Phase A: everybody committed, then notify, then count the wakeups.
    // ------------------------------------------------------------------
    {
      const int K = (r & 1) ? (int)NT : (int)std::max(1u, NT / 2u);

      g_part.store(K, std::memory_order_relaxed);
      g_committed.store(0, std::memory_order_relaxed);
      g_woke.store(0, std::memory_order_relaxed);
      g_doneA.store(0, std::memory_order_relaxed);
      g_cmd.store(1, std::memory_order_relaxed);
      g_gen.fetch_add(1, std::memory_order_release);

      // 1) force *all* participants into the committed waiter state
      const auto cdl = clk::now() + COMMIT_TIMEOUT;
      for (;;) {
        const bool ok = (g_committed.load(std::memory_order_acquire) == K) &&
                        (nf.num_waiters() == (size_t)K);
        if (ok) break;
        if (clk::now() > cdl) {
          std::fprintf(stderr, "  (committed=%d waiters=%zu expected=%d)\n",
                       g_committed.load(std::memory_order_relaxed),
                       nf.num_waiters(), K);
          fail("threads never reached the committed-waiter state "
               "(waiter count wrong or a waiter exited early)");
        }
        std::this_thread::sleep_for(50us);
      }
      // give them time to actually park inside the futex
      std::this_thread::sleep_for(1500us);

      // no wakeup may have happened before any notification
      if (g_woke.load(std::memory_order_acquire) != 0) {
        fail("a thread returned from commit_wait() before any notification");
      }
      if (nf.num_waiters() != (size_t)K) {
        fail("waiter count changed while all waiters were parked");
      }

      // 2) notify
      if (r & 1) {
        // exercise notify_one first; the following notify_all must still
        // release everybody that is left.
        nf.notify_one();
        std::this_thread::sleep_for(200us);
        nf.notify_all();
      }
      else {
        nf.notify_all();
      }

      // 3) exactly K threads must wake up, within the timeout
      wait_for(g_woke, K, WAKE_TIMEOUT,
               "lost wakeup: not all committed waiters returned from commit_wait()");
      wait_for(g_doneA, (int)NT, WAKE_TIMEOUT,
               "lost wakeup: a phase-A thread never finished");

      if (g_woke.load(std::memory_order_acquire) != K) {
        fail("wrong number of threads woke up in phase A");
      }
      if (nf.num_waiters() != 0) {
        std::fprintf(stderr, "  (waiters=%zu)\n", nf.num_waiters());
        fail("waiter count not restored to zero after phase A");
      }
    }

    // ------------------------------------------------------------------
    // Phase B: race prepare_wait/commit_wait against predicate + notify.
    // ------------------------------------------------------------------
    for (int it = 0; it < ITERS; ++it) {
      if (secs() > GLOBAL_DEADLINE) break;

      g_readyB.store(0, std::memory_order_relaxed);
      g_doneB.store(0, std::memory_order_relaxed);
      g_startB.store(0, std::memory_order_relaxed);
      g_pred.store(0, std::memory_order_relaxed);
      g_cmd.store(2, std::memory_order_relaxed);
      g_gen.fetch_add(1, std::memory_order_release);

      wait_for(g_readyB, (int)NT, COMMIT_TIMEOUT,
               "threads failed to enter the racy phase");

      g_startB.store(1, std::memory_order_release);
      tiny_delay((unsigned)((it * 17 + r * 5) % 128));

      g_pred.store(1, std::memory_order_seq_cst);   // predicate = true
      nf.notify_all();                              // ... then notify

      const auto ddl = clk::now() + WAKE_TIMEOUT;
      for (;;) {
        if (g_doneB.load(std::memory_order_acquire) == (int)NT) break;
        if (clk::now() > ddl) {
          std::fprintf(stderr, "  (done=%d expected=%u waiters=%zu iter=%d)\n",
                       g_doneB.load(std::memory_order_relaxed), NT,
                       nf.num_waiters(), it);
          fail("lost wakeup: thread stuck in commit_wait() after "
               "predicate + notify_all");
        }
        std::this_thread::sleep_for(100us);
      }

      if (nf.num_waiters() != 0) {
        std::fprintf(stderr, "  (waiters=%zu)\n", nf.num_waiters());
        fail("waiter count leaked after the racy phase");
      }
    }
  }

  // shut the workers down
  g_cmd.store(3, std::memory_order_relaxed);
  g_gen.fetch_add(1, std::memory_order_release);
  for (auto& t : ts) t.join();

  if (nf.num_waiters() != 0) {
    fail("waiter count not zero at shutdown");
  }

  std::fprintf(stderr, "no bug found (%.2fs)\n", secs());
  return 0;
}

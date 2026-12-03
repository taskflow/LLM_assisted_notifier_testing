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
// Lost-wakeup stress test for tf::AtomicNotifier.
//
// Every round:
//   1. all participating threads are driven into the committed waiter state
//      (prepare_wait -> commit_wait), which is verified via num_waiters() and
//      per-thread progress counters;
//   2. exactly one notification burst is issued;
//   3. the number of threads that return from commit_wait() must reach exactly
//      the expected count within a timeout (a timeout == lost wakeup/deadlock).
//
// A correct implementation must satisfy all of these, because in every mode the
// notification bumps the epoch while all participants are registered waiters:
//   - a waiter already blocked in the futex is woken by notify_all / notify_one,
//   - a waiter not yet blocked observes the new epoch and never blocks.
// ---------------------------------------------------------------------------

#include <algorithm>

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::microseconds;

static constexpr int  NUM_MODES        = 7;
static constexpr int  STAGE_TIMEOUT_MS = 2000;  // per blocking stage
static constexpr int  MAX_ROUNDS       = 4000;
static constexpr int  GLOBAL_BUDGET_MS = 13000; // keeps worst case well under 25s

// modes
enum : int {
  MODE_ALL_NOTIFY_ALL   = 0, // all committed, notify_all()
  MODE_ALL_NOTIFY_N      = 1, // all committed, notify_n(N)
  MODE_ALL_NOTIFY_ONE_N  = 2, // all committed, N x notify_one()
  MODE_PREPARED_GATED    = 3, // notify_all() after prepare_wait, before commit_wait
  MODE_PREPARED_RACY     = 4, // notify_all() the instant all threads prepared (racy)
  MODE_HALF_NOTIFY_ALL   = 5, // half of the threads committed, notify_all()
  MODE_ONE_NOTIFY_ONE    = 6  // single committed waiter, notify_one()
};

struct Shared {
  const int              N;
  tf::AtomicNotifier     notifier;

  std::atomic<int>       round{0};        // published round id
  std::atomic<int>       participants{0};
  std::atomic<int>       mode{0};

  std::atomic<int>       prepared{0};     // threads that finished prepare_wait
  std::atomic<int>       committed{0};    // threads about to call commit_wait
  std::atomic<int>       woke{0};         // threads that returned from commit_wait
  std::atomic<int>       acked{0};        // threads that finished the round
  std::atomic<int>       early{0};        // wakeups seen before any notify

  std::atomic<bool>      go_commit{false};
  std::atomic<bool>      notified{false};
  std::atomic<bool>      stop{false};

  explicit Shared(int n) : N(n), notifier(static_cast<size_t>(n)) {}
};

template <typename F>
static bool wait_for(F&& pred, int ms) {
  const auto t0 = clk::now();
  int spins = 0;
  while(!pred()) {
    if(clk::now() - t0 > milliseconds(ms)) {
      return false;
    }
    if(++spins < 8192) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(microseconds(100));
    }
  }
  return true;
}

static void worker(Shared* sp, int idx) {
  Shared& s = *sp;
  for(int r = 1; ; ++r) {
    // ---- wait until round r is published (or shutdown) --------------------
    int spins = 0;
    for(;;) {
      if(s.stop.load(std::memory_order_acquire)) {
        return;
      }
      if(s.round.load(std::memory_order_acquire) == r) {
        break;
      }
      if(++spins < 4096) {
        std::this_thread::yield();
      }
      else {
        std::this_thread::sleep_for(microseconds(50));
      }
    }

    const int P = s.participants.load(std::memory_order_relaxed);
    const int M = s.mode.load(std::memory_order_relaxed);

    if(idx < P) {
      // ---- canonical waiter protocol, predicate is always "false" ---------
      s.notifier.prepare_wait(static_cast<size_t>(idx));
      s.prepared.fetch_add(1, std::memory_order_release);

      if(M == MODE_PREPARED_GATED) {
        // hold here so the notify provably happens between prepare and commit
        int gs = 0;
        while(!s.go_commit.load(std::memory_order_acquire)) {
          if(++gs < 4096) std::this_thread::yield();
          else std::this_thread::sleep_for(microseconds(50));
        }
      }

      s.committed.fetch_add(1, std::memory_order_release);
      s.notifier.commit_wait(static_cast<size_t>(idx));

      // A committed waiter can only leave commit_wait once the epoch changed,
      // and only notify_* changes the epoch. Tolerate ~2ms of store visibility
      // slack before flagging a premature wakeup.
      if(!s.notified.load(std::memory_order_seq_cst)) {
        bool seen = false;
        for(int k = 0; k < 8 && !seen; ++k) {
          std::this_thread::sleep_for(microseconds(250));
          seen = s.notified.load(std::memory_order_seq_cst);
        }
        if(!seen) {
          s.early.fetch_add(1, std::memory_order_relaxed);
        }
      }

      s.woke.fetch_add(1, std::memory_order_release);
    }

    s.acked.fetch_add(1, std::memory_order_release);
  }
}

int main() {
  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  const int N = static_cast<int>(std::min(8u, std::max(4u, hw)));

  // Deliberately a local: on the fail() path std::exit() does not destroy it,
  // so the notifier's own destructor assertion is not tripped while threads
  // are still stuck inside commit_wait().
  Shared s(N);

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(N));
  for(int i = 0; i < N; ++i) {
    threads.emplace_back(worker, &s, i);
  }

  const auto t_start = clk::now();
  int r = 1;

  for(; r <= MAX_ROUNDS; ++r) {

    if(clk::now() - t_start > milliseconds(GLOBAL_BUDGET_MS)) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    const int mode = (r - 1) % NUM_MODES;

    int P = N;
    if(mode == MODE_HALF_NOTIFY_ALL) P = std::max(1, N / 2);
    if(mode == MODE_ONE_NOTIFY_ONE)  P = 1;

    // ---- arm the round --------------------------------------------------
    s.participants.store(P, std::memory_order_relaxed);
    s.mode.store(mode, std::memory_order_relaxed);
    s.prepared.store(0, std::memory_order_relaxed);
    s.committed.store(0, std::memory_order_relaxed);
    s.woke.store(0, std::memory_order_relaxed);
    s.acked.store(0, std::memory_order_relaxed);
    s.go_commit.store(false, std::memory_order_relaxed);
    s.notified.store(false, std::memory_order_relaxed);
    s.round.store(r, std::memory_order_release);

    // ---- (1) force everybody into the committed waiter state ------------
    if(mode == MODE_PREPARED_GATED || mode == MODE_PREPARED_RACY) {
      if(!wait_for([&]{ return s.prepared.load(std::memory_order_acquire) == P; },
                   STAGE_TIMEOUT_MS)) {
        std::fprintf(stderr, "round %d mode %d: only %d/%d threads reached prepare_wait\n",
                     r, mode, s.prepared.load(), P);
        fail("timeout waiting for threads to complete prepare_wait");
      }
      if(static_cast<int>(s.notifier.num_waiters()) != P) {
        std::fprintf(stderr, "round %d mode %d: num_waiters()=%zu expected %d\n",
                     r, mode, s.notifier.num_waiters(), (size_t)P ? P : P);
        fail("num_waiters() does not match the number of registered waiters");
      }
    }
    else {
      if(!wait_for([&]{ return s.committed.load(std::memory_order_acquire) == P; },
                   STAGE_TIMEOUT_MS)) {
        std::fprintf(stderr, "round %d mode %d: only %d/%d threads reached commit_wait\n",
                     r, mode, s.committed.load(), P);
        fail("timeout waiting for threads to enter commit_wait");
      }
      if(static_cast<int>(s.notifier.num_waiters()) != P) {
        std::fprintf(stderr, "round %d mode %d: num_waiters()=%zu expected %d\n",
                     r, mode, s.notifier.num_waiters(), P);
        fail("num_waiters() does not match the number of committed waiters");
      }
      // give the waiters time to actually block inside the futex
      std::this_thread::sleep_for(milliseconds(4));
    }

    // nobody may have left commit_wait yet: no notify has happened at all
    if(s.woke.load(std::memory_order_acquire) != 0) {
      std::fprintf(stderr, "round %d mode %d: %d thread(s) woke before any notify\n",
                   r, mode, s.woke.load());
      fail("thread returned from commit_wait before any notify (premature wakeup)");
    }

    // ---- notify exactly once (one burst) --------------------------------
    s.notified.store(true, std::memory_order_seq_cst);

    switch(mode) {
      case MODE_ALL_NOTIFY_ALL:
      case MODE_PREPARED_GATED:
      case MODE_PREPARED_RACY:
      case MODE_HALF_NOTIFY_ALL:
        s.notifier.notify_all();
        break;
      case MODE_ALL_NOTIFY_N:
        s.notifier.notify_n(static_cast<size_t>(N));
        break;
      case MODE_ALL_NOTIFY_ONE_N:
        for(int k = 0; k < P; ++k) {
          s.notifier.notify_one();
        }
        break;
      case MODE_ONE_NOTIFY_ONE:
        s.notifier.notify_one();
        break;
      default:
        break;
    }

    if(mode == MODE_PREPARED_GATED) {
      s.go_commit.store(true, std::memory_order_release);
    }

    // ---- (2)+(3) timeout-based deadlock detection & exact wake count -----
    if(!wait_for([&]{ return s.woke.load(std::memory_order_acquire) == P; },
                 STAGE_TIMEOUT_MS)) {
      std::fprintf(stderr,
                   "round %d mode %d: only %d of %d committed waiters woke up "
                   "(num_waiters()=%zu)\n",
                   r, mode, s.woke.load(), P, s.notifier.num_waiters());
      fail("lost wakeup: committed waiter(s) never returned from commit_wait");
    }

    const int woke = s.woke.load(std::memory_order_acquire);
    if(woke != P) {
      std::fprintf(stderr, "round %d mode %d: woke=%d expected=%d\n", r, mode, woke, P);
      fail("unexpected number of wakeups");
    }

    if(s.early.load(std::memory_order_relaxed) != 0) {
      fail("thread returned from commit_wait before any notify (premature wakeup)");
    }

    if(s.notifier.num_waiters() != 0) {
      std::fprintf(stderr, "round %d mode %d: num_waiters()=%zu after all wakeups\n",
                   r, mode, s.notifier.num_waiters());
      fail("waiter count is not zero after every waiter returned from commit_wait");
    }

    if(!wait_for([&]{ return s.acked.load(std::memory_order_acquire) == N; },
                 STAGE_TIMEOUT_MS)) {
      std::fprintf(stderr, "round %d mode %d: only %d/%d threads finished the round\n",
                   r, mode, s.acked.load(), N);
      fail("timeout waiting for threads to finish the round");
    }
  }

  s.stop.store(true, std::memory_order_release);
  for(auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "no bug found after %d rounds with %d threads\n", r - 1, N);
  return 0;
}

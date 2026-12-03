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
// Structure of one round:
//
//   * main opens the round by bumping `phase`; every worker thread then runs
//     the documented two-phase wait protocol:
//
//         prepare_wait(wid);
//         if (predicate) cancel_wait(wid); else { entered++; commit_wait(wid); }
//
//     `entered` is incremented *after* the predicate re-check and immediately
//     before commit_wait(), so once `entered == N` every thread is irrevocably
//     committed to waiting (requirement 1).  On even rounds we additionally
//     wait until num_waiters() == N, i.e. every thread is fully parked, which
//     is the strongest form of the committed waiter state.
//
//   * main sets the predicate and notifies exactly k waiters (k in [1, N]),
//     using notify_one() / notify_n() / notify_all().
//
//   * main then requires that *exactly* k threads return from commit_wait
//     (requirement 3):
//        - fewer than k within the timeout  -> lost wakeup / deadlock
//        - more than k                      -> spurious / over wakeup
//
//   * finally main releases the remaining N-k waiters with a single
//     notify_all() and requires all of them to wake (again with a timeout,
//     requirement 2).
//
// Every blocking wait in the test is bounded by a timeout so a lost wakeup
// shows up as a reported failure instead of a hang.  The whole run is bounded
// well below 25 seconds.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

struct Shared {
  explicit Shared(int n) : N(n), notifier(static_cast<size_t>(n)) {}
  const int                 N;
  tf::NonblockingNotifier   notifier;
  std::atomic<uint64_t>     phase{0};      // round currently opened by main
  std::atomic<int>          entered{0};    // threads that entered commit_wait
  std::atomic<int>          woken{0};      // threads that returned from the wait
  std::atomic<int>          predicate{0};  // user-level wait predicate
  std::atomic<int>          quit{0};
};

Shared* S = nullptr;   // intentionally leaked so that fail()/exit() is safe

inline void backoff(int& spins) {
  if(spins < 256) {
    ++spins;
    std::this_thread::yield();
  }
  else {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

void worker(int wid) {
  uint64_t myphase = 0;
  for(;;) {
    ++myphase;

    // wait for main to open this round (cheap, no busy burn)
    uint64_t p = S->phase.load(std::memory_order_acquire);
    while(p < myphase) {
      S->phase.wait(p, std::memory_order_acquire);
      p = S->phase.load(std::memory_order_acquire);
    }
    if(S->quit.load(std::memory_order_acquire)) {
      return;
    }

    // ---- two-phase wait protocol -----------------------------------------
    S->notifier.prepare_wait(static_cast<size_t>(wid));
    if(S->predicate.load(std::memory_order_seq_cst)) {
      // (cannot happen in this test: main only raises the predicate after all
      //  threads are committed; kept for protocol fidelity)
      S->notifier.cancel_wait(static_cast<size_t>(wid));
    }
    else {
      S->entered.fetch_add(1, std::memory_order_seq_cst);
      S->notifier.commit_wait(static_cast<size_t>(wid));
    }
    // ----------------------------------------------------------------------

    S->woken.fetch_add(1, std::memory_order_seq_cst);
  }
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  int N = static_cast<int>(hc == 0u ? 4u : hc);
  if(N < 4) N = 4;
  if(N > 8) N = 8;

  S = new Shared(N);

  std::vector<std::thread> ts;
  ts.reserve(static_cast<size_t>(N));
  for(int i = 0; i < N; ++i) {
    ts.emplace_back(worker, i);
  }

  const auto t0     = clk::now();
  const auto budget = std::chrono::seconds(14);   // stop launching new rounds
  const auto tmo    = std::chrono::seconds(3);    // per-wait deadlock timeout
  const int  MAX_ROUNDS = 1200;

  for(uint64_t round = 1; round <= static_cast<uint64_t>(MAX_ROUNDS); ++round) {

    if(clk::now() - t0 > budget) {
      break;
    }

    std::fprintf(stderr, "ROUND %llu\n", static_cast<unsigned long long>(round));

    const bool settled = (round % 2 == 0);                     // fully parked?
    const int  k       = 1 + static_cast<int>((round - 1) % static_cast<uint64_t>(N));

    // ---- open the round --------------------------------------------------
    S->entered.store(0, std::memory_order_relaxed);
    S->woken.store(0, std::memory_order_relaxed);
    S->predicate.store(0, std::memory_order_relaxed);
    S->phase.store(round, std::memory_order_seq_cst);
    S->phase.notify_all();

    // ---- (1) force every thread into the committed waiter state ----------
    {
      auto dl = clk::now() + tmo;
      int sp = 0;
      while(S->entered.load(std::memory_order_seq_cst) != N) {
        if(clk::now() > dl) {
          fail("timeout: threads never reached commit_wait (stuck in prepare/commit)");
        }
        backoff(sp);
      }
    }

    if(settled) {
      auto dl = clk::now() + tmo;
      int sp = 0;
      while(S->notifier.num_waiters() != static_cast<size_t>(N)) {
        if(clk::now() > dl) {
          fail("timeout: not all committed threads ever became parked waiters "
               "(commit_wait returned without waiting or hung)");
        }
        backoff(sp);
      }
    }

    if(S->woken.load(std::memory_order_seq_cst) != 0) {
      fail("thread returned from commit_wait before any notification "
           "(spurious wakeup / broken epoch handling)");
    }

    // ---- (2) publish predicate and notify exactly k waiters --------------
    S->predicate.store(1, std::memory_order_seq_cst);

    switch(round % 3) {
      case 0:
        for(int i = 0; i < k; ++i) {
          S->notifier.notify_one();
        }
        break;
      case 1:
        S->notifier.notify_n(static_cast<size_t>(k));
        break;
      default:
        if(k == N) {
          S->notifier.notify_all();
        }
        else {
          S->notifier.notify_n(static_cast<size_t>(k - 1));   // may be 0
          S->notifier.notify_one();
        }
        break;
    }

    // ---- (3) exactly k threads must wake up ------------------------------
    {
      auto dl = clk::now() + tmo;
      int sp = 0;
      for(;;) {
        int w = S->woken.load(std::memory_order_seq_cst);
        if(w > k) {
          fail("more threads woke up than were notified (over-wakeup)");
        }
        if(w == k) {
          break;
        }
        if(clk::now() > dl) {
          fail("timeout: notified waiter(s) never woke up (LOST WAKEUP / deadlock)");
        }
        backoff(sp);
      }
    }

    // stability window: make sure no extra thread sneaks out afterwards
    {
      auto until = clk::now() + std::chrono::microseconds(500);
      while(clk::now() < until) {
        if(S->woken.load(std::memory_order_seq_cst) > k) {
          fail("more threads woke up than were notified (delayed over-wakeup)");
        }
        std::this_thread::yield();
      }
    }

    if(settled) {
      size_t remaining = S->notifier.num_waiters();
      if(remaining != static_cast<size_t>(N - k)) {
        fail("unexpected number of committed waiters left after notification");
      }
    }

    // ---- (4) release everybody else with one notify_all ------------------
    S->notifier.notify_all();
    {
      auto dl = clk::now() + tmo;
      int sp = 0;
      for(;;) {
        int w = S->woken.load(std::memory_order_seq_cst);
        if(w > N) {
          fail("more wakeups observed than there are waiting threads");
        }
        if(w == N) {
          break;
        }
        if(clk::now() > dl) {
          fail("timeout: notify_all() failed to release all waiters (LOST WAKEUP / deadlock)");
        }
        backoff(sp);
      }
    }
  }

  // ---- shutdown ----------------------------------------------------------
  S->quit.store(1, std::memory_order_seq_cst);
  S->phase.fetch_add(1, std::memory_order_seq_cst);
  S->phase.notify_all();

  for(auto& t : ts) {
    t.join();
  }

  if(S->notifier.num_waiters() != 0) {
    fail("waiters still parked after all rounds completed (LOST WAKEUP)");
  }

  std::fprintf(stderr, "OK\n");
  return 0;
}

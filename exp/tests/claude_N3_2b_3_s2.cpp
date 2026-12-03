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
// Test: hammer the window between prepare_wait() and commit_wait().
//
// A waiter follows exactly the documented two-phase protocol:
//
//    if (predicate) act();
//    prepare_wait(wid);
//    if (predicate) { cancel_wait(wid); act(); }
//    commit_wait(wid);              <-- notifier call is interleaved here
//
// A controller thread waits until the waiter(s) have published that they are
// inside the window (after prepare_wait, or right before commit_wait), then
// sets the predicate (a token count) and issues exactly as many notifications
// as there are tokens.  A correct notifier must guarantee that every waiter
// either observes the predicate or is woken up: no waiter may stay parked.
//
// A waiter that never returns is a lost wake-up; it is detected with a
// generous timeout (5s) plus a "rescue" phase that proves the waiter was
// really parked inside the notifier.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

constexpr size_t NF_SIZE          = 4;      // notifier capacity
constexpr int    TRIALS_PER_ROUND = 64;
constexpr int    MAX_ROUNDS       = 1000;
constexpr double BUDGET_SEC       = 10.0;   // normal-run wall clock budget

inline void busy_spin(unsigned n) {
  static thread_local volatile unsigned sink = 0;
  for (unsigned i = 0; i < n; ++i) {
    sink = sink + 1u;
  }
}

struct Shared {
  tf::NonblockingNotifier* nf = nullptr;
  int W = 1;                              // number of waiter threads
  std::atomic<int> tokens{0};             // the user-defined predicate
  std::atomic<int> phase[NF_SIZE];        // per-waiter progress marker
  std::atomic<int> trial{0};              // published by the controller
  std::atomic<int> done{0};               // waiters finished with this trial
  std::atomic<int> quit{0};
  std::atomic<unsigned> delay_pre{0};     // spin inside the window
  std::atomic<unsigned> delay_commit{0};  // spin right before commit_wait
  Shared() {
    for (size_t i = 0; i < NF_SIZE; ++i) phase[i].store(0);
  }
};

// consume one token (the predicate) if any is available
inline bool try_take(std::atomic<int>& tok) {
  int t = tok.load(std::memory_order_seq_cst);
  while (t > 0) {
    if (tok.compare_exchange_weak(t, t - 1, std::memory_order_seq_cst,
                                            std::memory_order_seq_cst)) {
      return true;
    }
  }
  return false;
}

void waiter_fn(Shared* sh, int wid) {
  for (int t = 1; ; ++t) {
    // wait for the controller to start trial t
    for (;;) {
      if (sh->quit.load(std::memory_order_acquire)) return;
      if (sh->trial.load(std::memory_order_acquire) >= t) break;
      std::this_thread::yield();
    }

    const unsigned dp = sh->delay_pre.load(std::memory_order_relaxed);
    const unsigned dc = sh->delay_commit.load(std::memory_order_relaxed);

    sh->phase[wid].store(1, std::memory_order_release);

    for (;;) {
      if (try_take(sh->tokens)) break;                     // predicate true

      sh->nf->prepare_wait(static_cast<size_t>(wid));      // enter window
      sh->phase[wid].store(2, std::memory_order_release);
      busy_spin(dp);

      if (try_take(sh->tokens)) {                          // predicate true
        sh->nf->cancel_wait(static_cast<size_t>(wid));
        break;
      }

      sh->phase[wid].store(3, std::memory_order_release);  // about to commit
      busy_spin(dc);
      sh->nf->commit_wait(static_cast<size_t>(wid));       // may park
      sh->phase[wid].store(4, std::memory_order_release);
    }

    sh->phase[wid].store(5, std::memory_order_release);
    sh->done.fetch_add(1, std::memory_order_release);
  }
}

} // namespace

int main() {

  // heap allocated: on the failure path we exit() and do not want the
  // destructor's internal assertion to mask the reported reason.
  auto* nf = new tf::NonblockingNotifier(NF_SIZE);

  const auto t_begin = clk::now();

  for (int round = 1; round <= MAX_ROUNDS; ++round) {

    if (std::chrono::duration<double>(clk::now() - t_begin).count() > BUDGET_SEC) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    Shared sh;
    sh.nf = nf;
    sh.W  = 1 + (round % 2);              // 1 or 2 concurrent waiters
    const int  mode    = (round / 2) % 3; // where the notify is injected
    const bool use_all = ((round / 6) % 2) == 1;

    std::vector<std::thread> ws;
    ws.reserve(static_cast<size_t>(sh.W));
    for (int i = 0; i < sh.W; ++i) {
      ws.emplace_back(waiter_fn, &sh, i);
    }

    for (int t = 1; t <= TRIALS_PER_ROUND; ++t) {

      unsigned h = static_cast<unsigned>(round * 7919 + t * 104729);
      h ^= h >> 13; h *= 2654435761u; h ^= h >> 15;

      // ---- reset the trial state (all waiters are idle here) --------------
      sh.tokens.store(0, std::memory_order_relaxed);
      for (int i = 0; i < sh.W; ++i) {
        sh.phase[i].store(0, std::memory_order_relaxed);
      }
      sh.done.store(0, std::memory_order_relaxed);
      sh.delay_pre.store(mode == 0 ? (h & 255u) + 32u : (h & 7u),
                         std::memory_order_relaxed);
      sh.delay_commit.store(mode == 1 ? ((h >> 8) & 63u) : 0u,
                            std::memory_order_relaxed);
      sh.trial.store(t, std::memory_order_release);

      // ---- wait until the waiters are inside the targeted window ---------
      const int target = (mode == 0) ? 2 : 3;
      const auto spin_dl = clk::now() + std::chrono::milliseconds(5);
      for (int it = 0;; ++it) {
        bool all = true;
        for (int i = 0; i < sh.W; ++i) {
          if (sh.phase[i].load(std::memory_order_acquire) < target) {
            all = false;
            break;
          }
        }
        if (all) break;
        if ((it & 255) == 255) {
          if (clk::now() > spin_dl) break;   // do not spin forever
          std::this_thread::yield();
        }
      }

      // mode 2: let the waiters actually park inside commit_wait first
      if (mode == 2) {
        std::this_thread::sleep_for(std::chrono::microseconds(50 + (h % 50)));
      }

      // ---- set the predicate, then notify --------------------------------
      sh.tokens.store(sh.W, std::memory_order_seq_cst);
      if (use_all) {
        nf->notify_all();
      }
      else {
        for (int i = 0; i < sh.W; ++i) nf->notify_one();
      }

      // ---- every waiter must make progress -------------------------------
      const auto dl = clk::now() + std::chrono::seconds(5);
      while (sh.done.load(std::memory_order_acquire) != sh.W) {
        if (clk::now() > dl) {
          bool recovered = false;
          for (int k = 0; k < 200; ++k) {
            nf->notify_all();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (sh.done.load(std::memory_order_acquire) == sh.W) {
              recovered = true;
              break;
            }
          }
          std::fprintf(stderr,
            "stuck: round=%d trial=%d mode=%d waiters=%d notify_all=%d "
            "phase0=%d phase1=%d tokens=%d recovered=%d\n",
            round, t, mode, sh.W, (int)use_all,
            sh.phase[0].load(), (sh.W > 1 ? sh.phase[1].load() : -1),
            sh.tokens.load(), (int)recovered);
          if (recovered) {
            fail("lost wake-up: a waiter stayed parked although the predicate "
                 "was set before a notify issued in the "
                 "prepare_wait/commit_wait window");
          }
          fail("waiter never returned from the prepare_wait/commit_wait "
               "protocol (deadlock in the two-phase wait)");
        }
        std::this_thread::yield();
      }

      if (sh.tokens.load(std::memory_order_relaxed) != 0) {
        fail("predicate accounting broken: not every waiter consumed exactly "
             "one token before leaving the wait protocol");
      }
      if (nf->num_waiters() != 0) {
        fail("notifier still reports committed waiters after all waiters "
             "returned from the wait protocol");
      }
    }

    sh.quit.store(1, std::memory_order_release);
    for (auto& th : ws) th.join();
  }

  if (nf->num_waiters() != 0) {
    fail("notifier still reports committed waiters at the end of the test");
  }

  delete nf;   // also exercises the notifier's internal state assertion
  std::fprintf(stderr, "no bug found\n");
  return 0;
}

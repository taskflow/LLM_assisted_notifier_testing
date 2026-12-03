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
// Structure of one round:
//
//   1) every worker thread executes the full two-phase wait protocol
//      (prepare_wait -> recheck predicate -> commit_wait) and parks;
//      the main thread spins on num_waiters() until *all* T workers are
//      fully committed waiters (i.e. pushed on the stack AND parked).
//      Only then does it publish the predicate and notify.  This removes
//      the prepare/commit race so that any missing wakeup can only come
//      from the notify/stack/unpark logic itself.
//
//   2) the main thread notifies exactly K waiters (using a different
//      notification flavour each round: notify_n, repeated notify_one,
//      notify_all, concurrent notify_one, concurrent notify_n).
//
//   3) the main thread requires *exactly* K wakeups:
//        - fewer than K within the timeout  -> lost wakeup / deadlock
//        - more than K                      -> spurious over-notification
//        - num_waiters() must equal T - K   -> nobody else was signalled
//
//   4) the remaining T-K waiters are released with notify_all(); all T
//      threads must be awake before the round-end gate is opened.
//
// Every wait in the main thread is bounded by a timeout, so a lost wakeup
// shows up as a reported failure instead of a hang.
// ---------------------------------------------------------------------------

#include <algorithm>

using clk = std::chrono::steady_clock;

static unsigned                 T = 8;         // number of waiter threads
static tf::NonblockingNotifier* NOTIFIER = nullptr;  // deliberately leaked

static std::atomic<unsigned> g_woken{0};   // wakeups in the current round
static std::atomic<unsigned> g_gate {0};   // round-end gate (monotonic)
static std::atomic<int>      g_go   {0};   // the wait predicate
static std::atomic<int>      g_stop {0};   // shutdown flag

static const std::chrono::milliseconds PHASE_TIMEOUT{5000};

template <typename F>
static bool spin_until(F&& pred, std::chrono::milliseconds timeout) {
  const auto t0 = clk::now();
  while(!pred()) {
    if(clk::now() - t0 > timeout) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

static void worker(unsigned wid) {

  unsigned mygate = 0;

  for(;;) {

    if(g_stop.load(std::memory_order_acquire)) {
      return;
    }

    // ---- canonical two-phase wait -----------------------------------------
    if(!g_go.load(std::memory_order_acquire)) {
      NOTIFIER->prepare_wait(wid);
      if(g_go.load(std::memory_order_acquire)) {
        NOTIFIER->cancel_wait(wid);
      }
      else {
        NOTIFIER->commit_wait(wid);   // parks here until notified
      }
    }

    // ---- woke up ----------------------------------------------------------
    g_woken.fetch_add(1, std::memory_order_acq_rel);

    // ---- wait for the main thread to open the next round -------------------
    ++mygate;
    while(g_gate.load(std::memory_order_acquire) != mygate) {
      std::this_thread::yield();
    }
  }
}

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }
  T = std::min(16u, std::max(4u, hc));

  // leaked on purpose: on an early std::exit() from fail() some threads may
  // still be parked, and running ~NonblockingNotifier() would trip its own
  // internal assertion instead of reporting our diagnosis.
  NOTIFIER = new tf::NonblockingNotifier(T);

  std::vector<std::thread> workers;
  workers.reserve(T);
  for(unsigned i=0; i<T; ++i) {
    workers.emplace_back(worker, i);
  }

  const auto     t_start    = clk::now();
  const auto     budget     = std::chrono::seconds(14);
  const unsigned MAX_ROUNDS = 4000;

  unsigned round = 0;

  for(round = 1; round <= MAX_ROUNDS; ++round) {

    if(clk::now() - t_start > budget) {
      --round;
      break;
    }

    std::fprintf(stderr, "ROUND %u\n", round);

    // ---------------------------------------------------------------------
    // 1) force *all* threads into the committed waiter state
    // ---------------------------------------------------------------------
    if(!spin_until([]{ return NOTIFIER->num_waiters() == static_cast<size_t>(T); },
                   PHASE_TIMEOUT)) {
      std::fprintf(stderr,
        "only %zu of %u threads became committed waiters\n",
        NOTIFIER->num_waiters(), T);
      fail("threads failed to reach the committed waiter state (timeout)");
    }

    // ---------------------------------------------------------------------
    // 2) publish the predicate, then notify exactly k waiters
    // ---------------------------------------------------------------------
    unsigned k    = 1 + (round % T);   // in [1, T]
    unsigned mode = round % 5;

    g_go.store(1, std::memory_order_release);

    switch(mode) {

      case 0:
        NOTIFIER->notify_n(k);
      break;

      case 1:
        for(unsigned i=0; i<k; ++i) {
          NOTIFIER->notify_one();
        }
      break;

      case 2:
        k = T;
        NOTIFIER->notify_all();
      break;

      case 3: {                        // k concurrent notify_one()
        std::vector<std::thread> ns;
        ns.reserve(k);
        for(unsigned i=0; i<k; ++i) {
          ns.emplace_back([]{ NOTIFIER->notify_one(); });
        }
        for(auto& t : ns) {
          t.join();
        }
      }
      break;

      default: {                       // two concurrent notify_n()
        if(k < 2) {
          NOTIFIER->notify_n(k);
        }
        else {
          unsigned a = k / 2;          // a, b are both < T  => no notify_all
          unsigned b = k - a;
          std::thread t1([a]{ NOTIFIER->notify_n(a); });
          std::thread t2([b]{ NOTIFIER->notify_n(b); });
          t1.join();
          t2.join();
        }
      }
      break;
    }

    // ---------------------------------------------------------------------
    // 3) exactly k threads must wake up
    // ---------------------------------------------------------------------
    {
      const auto t0 = clk::now();
      for(;;) {
        unsigned w = g_woken.load(std::memory_order_acquire);
        if(w > k) {
          std::fprintf(stderr, "mode=%u: %u threads woke up, expected %u\n",
                       mode, w, k);
          fail("too many threads woke up (spurious/over-notification)");
        }
        if(w == k) {
          break;
        }
        if(clk::now() - t0 > PHASE_TIMEOUT) {
          std::fprintf(stderr,
            "mode=%u: only %u of %u notified threads woke up "
            "(%u committed waiters left)\n",
            mode, w, k, static_cast<unsigned>(NOTIFIER->num_waiters()));
          fail("lost wakeup: notified threads never woke up (timeout)");
        }
        std::this_thread::yield();
      }
    }

    // all notifications have completed and the k wakeups are observed, so the
    // set of still-committed waiters must be exactly T - k.
    {
      size_t remaining = NOTIFIER->num_waiters();
      if(remaining != static_cast<size_t>(T - k)) {
        std::fprintf(stderr,
          "mode=%u: %zu committed waiters remain, expected %u\n",
          mode, remaining, T - k);
        fail("wrong number of committed waiters remain after notification");
      }
    }

    // small grace window: nobody else is allowed to wake up
    std::this_thread::sleep_for(std::chrono::microseconds(200));
    if(g_woken.load(std::memory_order_acquire) != k) {
      std::fprintf(stderr, "mode=%u: %u wakeups after grace window, expected %u\n",
                   mode, g_woken.load(std::memory_order_acquire), k);
      fail("extra threads woke up without being notified");
    }

    // ---------------------------------------------------------------------
    // 4) release the remaining committed waiters
    // ---------------------------------------------------------------------
    if(k < T) {
      NOTIFIER->notify_all();
      if(!spin_until([]{ return g_woken.load(std::memory_order_acquire) == T; },
                     PHASE_TIMEOUT)) {
        std::fprintf(stderr,
          "notify_all(): only %u of %u threads awake (%zu still committed)\n",
          g_woken.load(std::memory_order_acquire), T, NOTIFIER->num_waiters());
        fail("lost wakeup: notify_all() left committed waiters parked (timeout)");
      }
    }

    if(g_woken.load(std::memory_order_acquire) != T) {
      fail("unexpected wakeup count at end of round");
    }

    // ---- open the next round ---------------------------------------------
    g_woken.store(0, std::memory_order_relaxed);
    g_go.store(0, std::memory_order_relaxed);
    g_gate.fetch_add(1, std::memory_order_release);
  }

  // ------------------------------------------------------------------------
  // shutdown: every worker is parked on the round-end gate here
  // ------------------------------------------------------------------------
  g_stop.store(1, std::memory_order_release);
  g_gate.fetch_add(1, std::memory_order_release);

  for(auto& t : workers) {
    t.join();
  }

  if(NOTIFIER->num_waiters() != 0) {
    fail("waiters still parked after shutdown");
  }

  std::fprintf(stderr, "no bug found (%u rounds, %u threads)\n", round, T);
  return 0;
}

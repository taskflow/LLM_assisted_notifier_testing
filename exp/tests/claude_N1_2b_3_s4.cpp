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
// The test below hammers the two-phase wait protocol of NonblockingNotifier:
//
//    prepare_wait(wid)      <-- waiter publishes its intent to wait
//        ... WINDOW ...     <-- a notifier fires exactly here
//    re-check predicate
//    commit_wait(wid) / cancel_wait(wid)
//
// A correct implementation guarantees that a notification issued *after* the
// predicate was set can never be lost, no matter where inside the window it
// lands: the waiter either observes the predicate on its re-check, or the
// notifier observes the (pre-)waiter and releases it.  Any lost wake-up shows
// up here as a waiter that never makes progress, which we detect with a
// bounded spin and report through fail().
// ---------------------------------------------------------------------------

namespace {

using Clock = std::chrono::steady_clock;

Clock::time_point g_start;

inline double since(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

inline double elapsed_s() { return since(g_start); }

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// Bounded spin: if the predicate does not become true within 'secs', we
// consider the notifier to have lost a wake-up and report it.
template <typename Pred>
void spin_until(Pred p, const char* msg, double secs = 5.0) {
  auto t0 = Clock::now();
  unsigned long n = 0;
  while (!p()) {
    ++n;
    if ((n & 127) == 0) {
      std::this_thread::yield();
    }
    else {
      cpu_relax();
    }
    if ((n & 8191) == 0 && since(t0) > secs) {
      fail(msg);
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 1: one waiter, one notifier, notification injected precisely inside
//          the prepare_wait / commit_wait window.
// ---------------------------------------------------------------------------
void phase1(int round, int iters) {

  tf::NonblockingNotifier nf(1);

  std::atomic<uint64_t> window{0};   // waiter published "I am inside the window"
  std::atomic<uint64_t> pred  {0};   // the user-level predicate (tagged)
  std::atomic<uint64_t> done  {0};   // waiter acknowledged the notification

  std::thread waiter([&]{
    for (int i = 0; i < iters; ++i) {
      const uint64_t tag = static_cast<uint64_t>(i) + 1;
      // canonical usage of the two-phase protocol
      while (pred.load(std::memory_order_seq_cst) != tag) {
        nf.prepare_wait(0);
        window.store(tag, std::memory_order_seq_cst);
        // widen (or shrink) the window in a varying fashion so that the
        // notification sometimes lands before the re-check and sometimes
        // after it (i.e. while we are inside commit_wait).
        const int sp = (i * 7) % 40;
        for (int k = 0; k < sp; ++k) {
          cpu_relax();
        }
        if (pred.load(std::memory_order_seq_cst) == tag) {
          nf.cancel_wait(0);
          break;
        }
        nf.commit_wait(0);
      }
      done.store(tag, std::memory_order_seq_cst);
    }
  });

  uint32_t rng = 0x9e3779b9u ^ static_cast<uint32_t>(round * 2654435761u);

  for (int i = 0; i < iters; ++i) {
    const uint64_t tag = static_cast<uint64_t>(i) + 1;

    spin_until([&]{ return window.load(std::memory_order_seq_cst) == tag; },
               "phase1: waiter never reached the prepare_wait window");

    rng = rng * 1664525u + 1013904223u;
    const unsigned d = (rng >> 16) % 48u;
    for (unsigned k = 0; k < d; ++k) {
      cpu_relax();
    }

    // predicate first, then notify -- the protocol's contract
    pred.store(tag, std::memory_order_seq_cst);
    switch ((rng >> 8) % 3u) {
      case 0:  nf.notify_one();  break;
      case 1:  nf.notify_all();  break;
      default: nf.notify_n(1);   break;
    }

    spin_until([&]{ return done.load(std::memory_order_seq_cst) == tag; },
               "phase1: lost wake-up -- waiter stuck after a notification "
               "issued inside the prepare_wait/commit_wait window");
  }

  waiter.join();

  if (nf.num_waiters() != 0) {
    fail("phase1: notifier still reports committed waiters after the waiter finished");
  }
}

// ---------------------------------------------------------------------------
// Phase 2: several waiters cycling through the two-phase protocol while a
//          producer publishes work and notifies.  The producer waits for each
//          item to be consumed, so any lost wake-up (all consumers parked with
//          work available) is caught immediately.
// ---------------------------------------------------------------------------
void phase2(int round, int nconsumers, int nitems) {

  tf::NonblockingNotifier nf(static_cast<size_t>(nconsumers));

  std::atomic<int64_t> items   {0};
  std::atomic<int64_t> consumed{0};
  std::atomic<int>     exited  {0};
  std::atomic<bool>    stop    {false};

  std::vector<std::thread> ts;
  ts.reserve(static_cast<size_t>(nconsumers));

  for (int w = 0; w < nconsumers; ++w) {
    ts.emplace_back([&, w]{
      const size_t wid = static_cast<size_t>(w);
      for (;;) {
        // try to grab an item
        int64_t v = items.load(std::memory_order_seq_cst);
        bool took = false;
        while (v > 0) {
          if (items.compare_exchange_weak(v, v - 1,
                                          std::memory_order_seq_cst,
                                          std::memory_order_seq_cst)) {
            took = true;
            break;
          }
        }
        if (took) {
          consumed.fetch_add(1, std::memory_order_seq_cst);
          continue;
        }
        if (stop.load(std::memory_order_seq_cst)) {
          break;
        }
        nf.prepare_wait(wid);
        if (items.load(std::memory_order_seq_cst) > 0 ||
            stop.load(std::memory_order_seq_cst)) {
          nf.cancel_wait(wid);
          continue;
        }
        nf.commit_wait(wid);
      }
      exited.fetch_add(1, std::memory_order_seq_cst);
    });
  }

  uint32_t rng = 0x85ebca6bu ^ static_cast<uint32_t>(round * 40503u + 17u);

  for (int i = 0; i < nitems; ++i) {
    items.fetch_add(1, std::memory_order_seq_cst);
    rng = rng * 1664525u + 1013904223u;
    switch ((rng >> 13) % 4u) {
      case 0:  nf.notify_one(); break;
      case 1:  nf.notify_n(1);  break;
      case 2:  nf.notify_n(2);  break;
      default: nf.notify_all(); break;
    }
    spin_until([&]{
                 return consumed.load(std::memory_order_seq_cst) >=
                        static_cast<int64_t>(i) + 1;
               },
               "phase2: lost wake-up -- a published item was never consumed "
               "(all waiters parked while work was available)");
  }

  // teardown
  stop.store(true, std::memory_order_seq_cst);
  {
    auto t0 = Clock::now();
    for (;;) {
      nf.notify_all();
      if (exited.load(std::memory_order_seq_cst) == nconsumers) {
        break;
      }
      if (since(t0) > 5.0) {
        fail("phase2: consumers failed to leave the waiting set after notify_all");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }

  for (auto& t : ts) {
    t.join();
  }

  if (items.load(std::memory_order_seq_cst) != 0) {
    fail("phase2: items remained unconsumed at the end of the round");
  }
  if (consumed.load(std::memory_order_seq_cst) != static_cast<int64_t>(nitems)) {
    fail("phase2: number of consumed items differs from the number produced");
  }
  if (nf.num_waiters() != 0) {
    fail("phase2: notifier still reports committed waiters after all consumers exited");
  }
}

} // anonymous namespace

int main() {

  g_start = Clock::now();

  const int    MAX_ROUNDS   = 100;
  const double TIME_BUDGET  = 12.0;   // seconds of rounds; worst case stays < 25s

  for (int r = 1; r <= MAX_ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    phase1(r, 3000);
    phase2(r, 4, 400);

    if (elapsed_s() > TIME_BUDGET) {
      break;
    }
  }

  return 0;
}

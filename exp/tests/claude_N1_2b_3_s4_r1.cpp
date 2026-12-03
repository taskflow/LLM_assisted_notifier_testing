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

#include <memory>
#include <cstdint>
#include <algorithm>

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

// Fine-grained busy delay (~1-4 cycles per step, NO memory barrier of any kind).
// This resolution is what lets us sweep the notification across the few-cycle
// store-buffer window around the waiter's prewait RMW.
inline void fine_delay(unsigned n) {
  unsigned x = n + 1u;
  for (unsigned i = 0; i < n; ++i) {
#if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("" : "+r"(x));   // no "memory" clobber on purpose
#else
    volatile unsigned t = x; x = t;
#endif
    x = x * 1664525u + 1013904223u;
  }
#if defined(__GNUC__) || defined(__clang__)
  __asm__ __volatile__("" : : "r"(x));
#endif
}

// ---------------------------------------------------------------------------
// Phase 1: tight ping-pong pairs.
//
//   waiter                                  notifier
//   ------                                  --------
//   spin until ready==i                     ready = i            (relaxed)
//   tiny jitter                             fine_delay(sweep)
//   while(pred != i) {                      pred = i             (relaxed)
//      prepare_wait(0);   <-- RMW           notify_{one,all,n}()
//      if(pred == i) cancel_wait(0);
//      else          commit_wait(0);
//   }
//   done = i
//
// There is deliberately NOTHING between prepare_wait() and the re-check, and
// every predicate access is relaxed: the only thing that can prevent a lost
// wake-up is the seq_cst fence that prepare_wait() is supposed to execute.
// ---------------------------------------------------------------------------
struct alignas(128) Pair {
  tf::NonblockingNotifier nf;
  alignas(128) std::atomic<uint64_t> ready{0};
  alignas(128) std::atomic<uint64_t> pred {0};
  alignas(128) std::atomic<uint64_t> done {0};
  Pair() : nf(1) {}
};

void phase1(int round, unsigned npairs, uint64_t iters, unsigned span) {

  std::vector<std::unique_ptr<Pair>> pairs;
  pairs.reserve(npairs);
  for (unsigned i = 0; i < npairs; ++i) {
    pairs.emplace_back(new Pair());
  }

  std::vector<std::thread> ts;
  ts.reserve(2u * npairs);

  for (unsigned p = 0; p < npairs; ++p) {

    Pair* P = pairs[p].get();

    // ---------------- waiter ----------------
    ts.emplace_back([P, iters, round, p]{
      uint32_t rng = 0x9e3779b9u ^ static_cast<uint32_t>(round * 2654435761u)
                                 ^ static_cast<uint32_t>(p * 40503u + 7u);
      for (uint64_t i = 1; i <= iters; ++i) {

        unsigned long k = 0;
        while (P->ready.load(std::memory_order_relaxed) != i) {
          if ((++k & 4095u) == 0) std::this_thread::yield();
          else                    cpu_relax();
        }

        rng = rng * 1664525u + 1013904223u;
        fine_delay((rng >> 15) & 31u);

        // Pre-touch of the predicate line keeps the re-check below cheap.
        while (P->pred.load(std::memory_order_acquire) != i) {
          P->nf.prepare_wait(0);
          // ---- critical: no fence / store / call may appear here ----
          if (P->pred.load(std::memory_order_relaxed) == i) {
            P->nf.cancel_wait(0);
            break;
          }
          P->nf.commit_wait(0);
        }

        P->done.store(i, std::memory_order_relaxed);
      }
    });

    // ---------------- notifier ----------------
    ts.emplace_back([P, iters, round, p, span]{
      uint32_t rng = 0x85ebca6bu ^ static_cast<uint32_t>(round * 2246822519u)
                                 ^ static_cast<uint32_t>(p * 2654435761u + 13u);
      for (uint64_t i = 1; i <= iters; ++i) {

        P->ready.store(i, std::memory_order_relaxed);

        rng = rng * 1664525u + 1013904223u;
        fine_delay((rng >> 9) & (span - 1u));

        // predicate first, then notify -- the protocol's contract
        P->pred.store(i, std::memory_order_relaxed);
        switch ((rng >> 5) % 3u) {
          case 0:  P->nf.notify_one(); break;
          case 1:  P->nf.notify_all(); break;
          default: P->nf.notify_n(1);  break;
        }

        auto t0 = Clock::now();
        unsigned long k = 0;
        while (P->done.load(std::memory_order_relaxed) != i) {
          if ((++k & 1023u) == 0) {
            std::this_thread::yield();
            if (since(t0) > 4.0) {
              fail("phase1: lost wake-up -- waiter parked although the "
                   "predicate was published before the notification "
                   "(missing ordering in prepare_wait)");
            }
          }
          else {
            cpu_relax();
          }
        }
      }
    });
  }

  for (auto& t : ts) t.join();

  for (auto& p : pairs) {
    if (p->nf.num_waiters() != 0) {
      fail("phase1: notifier still reports committed waiters after the round");
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 2: one producer, several consumers on one notifier.  Same discipline:
// the re-check right after prepare_wait() is a bare relaxed load.
// ---------------------------------------------------------------------------
void phase2(int round, unsigned nconsumers, int nitems) {

  tf::NonblockingNotifier nf(nconsumers);

  std::atomic<int64_t>  items   {0};
  std::atomic<int64_t>  consumed{0};
  std::atomic<unsigned> exited  {0};
  std::atomic<bool>     stop    {false};

  std::vector<std::thread> ts;
  ts.reserve(nconsumers);

  for (unsigned w = 0; w < nconsumers; ++w) {
    ts.emplace_back([&, w]{
      const size_t wid = w;
      for (;;) {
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
        // ---- critical: bare relaxed re-check, no barrier in between ----
        if (items.load(std::memory_order_relaxed) > 0 ||
            stop .load(std::memory_order_relaxed)) {
          nf.cancel_wait(wid);
          continue;
        }
        nf.commit_wait(wid);
      }
      exited.fetch_add(1, std::memory_order_seq_cst);
    });
  }

  uint32_t rng = 0xc2b2ae35u ^ static_cast<uint32_t>(round * 40503u + 17u);

  for (int i = 0; i < nitems; ++i) {

    items.fetch_add(1, std::memory_order_seq_cst);

    rng = rng * 1664525u + 1013904223u;
    switch ((rng >> 13) % 4u) {
      case 0:  nf.notify_one(); break;
      case 1:  nf.notify_n(1);  break;
      case 2:  nf.notify_n(2);  break;
      default: nf.notify_all(); break;
    }

    auto t0 = Clock::now();
    unsigned long k = 0;
    while (consumed.load(std::memory_order_seq_cst) < static_cast<int64_t>(i) + 1) {
      if ((++k & 1023u) == 0) {
        std::this_thread::yield();
        if (since(t0) > 4.0) {
          fail("phase2: lost wake-up -- a published item was never consumed "
               "(all waiters parked while work was available)");
        }
      }
      else {
        cpu_relax();
      }
    }
  }

  stop.store(true, std::memory_order_seq_cst);
  {
    auto t0 = Clock::now();
    for (;;) {
      nf.notify_all();
      if (exited.load(std::memory_order_seq_cst) == nconsumers) break;
      if (since(t0) > 4.0) {
        fail("phase2: consumers failed to leave the waiting set after notify_all");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }

  for (auto& t : ts) t.join();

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

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;

  unsigned npairs = hw / 2;
  if (npairs < 1) npairs = 1;
  if (npairs > 4) npairs = 4;

  unsigned nconsumers = (hw > 2) ? std::min(4u, hw - 1u) : 2u;

  const int    MAX_ROUNDS  = 100000;
  const double TIME_BUDGET = 10.0;   // new rounds are only started below this

  for (int r = 1; r <= MAX_ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    // sweep the notification across progressively wider alignment regimes
    const unsigned span = 1u << (5 + (r % 7));   // 32, 64, ... 2048

    phase1(r, npairs, 20000, span);

    if (elapsed_s() > TIME_BUDGET) break;

    phase2(r, nconsumers, 800);

    if (elapsed_s() > TIME_BUDGET) break;
  }

  return 0;
}

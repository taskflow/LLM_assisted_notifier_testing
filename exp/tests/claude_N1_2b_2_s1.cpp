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
// Each pair of threads (producer + consumer) owns its own single-waiter
// notifier.  Every iteration the two threads are aligned on a gate and then
// each burns a random nanosecond-scale delay, so that the producer's
// "predicate = true; notify()" lands right inside the consumer's
// "prepare_wait(); re-check predicate" window.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

inline double secs_since(const clk::time_point& t) {
  return std::chrono::duration<double>(clk::now() - t).count();
}

inline void cpu_relax() {
#if defined(__i386__) || defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

// very fine grained delay (a few cycles per unit), thread-private sink so that
// it does not create any cross-core traffic of its own
inline void tiny_delay(uint32_t n, volatile uint32_t* sink) {
  for (uint32_t k = 0; k < n; ++k) {
    *sink = *sink + 1u;
  }
}

inline uint32_t xrand(uint32_t& s) {
  s ^= s << 13; s ^= s >> 17; s ^= s << 5;
  return s;
}

struct Pair {
  tf::NonblockingNotifier* nf {nullptr};
  alignas(64) std::atomic<uint64_t> gate{0};        // producer -> consumer
  alignas(64) std::atomic<uint64_t> seq{0};         // the wait predicate
  alignas(64) std::atomic<uint64_t> cons_target{0}; // diagnostics only
  alignas(64) std::atomic<uint64_t> cons_done{0};   // consumer -> producer
  alignas(64) std::atomic<uint64_t> prod_done{0};   // set AFTER notify() returns
  alignas(64) uint64_t pad{0};
};

constexpr uint64_t ITERS_PER_ROUND = 1000;

std::atomic<uint64_t> g_round{0};
std::atomic<int>      g_arrived{0};
std::atomic<int>      g_finished{0};
std::atomic<bool>     g_abort{false};

Pair* g_pairs = nullptr;
int   g_P     = 0;

// ---------------------------------------------------------------------------
// consumer: the waiter, follows exactly the documented two-phase protocol
// ---------------------------------------------------------------------------
void consumer_fn(Pair* p, uint32_t seed) {
  volatile uint32_t sink = 0;
  uint32_t rs = seed | 1u;
  uint64_t i  = 0;
  uint64_t spins;

  for (uint64_t r = 1; ; ++r) {

    spins = 0;
    while (g_round.load(std::memory_order_acquire) < r) {
      if (g_abort.load(std::memory_order_relaxed)) goto done;
      if (((++spins) & 4095u) == 0) std::this_thread::yield(); else cpu_relax();
    }

    for (uint64_t k = 0; k < ITERS_PER_ROUND; ++k) {

      ++i;
      p->cons_target.store(i, std::memory_order_relaxed);

      // rendezvous with the producer
      spins = 0;
      while (p->gate.load(std::memory_order_relaxed) < i) {
        if (g_abort.load(std::memory_order_relaxed)) goto done;
        if (((++spins) & 4095u) == 0) std::this_thread::yield(); else cpu_relax();
      }

      // random sub-100ns offset so that the two sides sweep across each other
      tiny_delay(xrand(rs) & 15u, &sink);

      // ---- documented wait protocol ----------------------------------------
      while (p->seq.load(std::memory_order_relaxed) < i) {
        if (g_abort.load(std::memory_order_relaxed)) goto done;

        p->nf->prepare_wait(0);
        if (p->seq.load(std::memory_order_relaxed) >= i) {   // racing re-check
          p->nf->cancel_wait(0);
          break;
        }
        p->nf->commit_wait(0);                                // may park here

        // bounded post-wake re-check (also removes any theoretical staleness)
        for (int t = 0; t < 128; ++t) {
          if (p->seq.load(std::memory_order_seq_cst) >= i) break;
          cpu_relax();
        }
      }
      // ----------------------------------------------------------------------

      p->cons_done.store(i, std::memory_order_release);
    }

    g_arrived.fetch_add(1, std::memory_order_acq_rel);
  }

done:
  g_finished.fetch_add(1, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// producer: sets the predicate then notifies
// ---------------------------------------------------------------------------
void producer_fn(Pair* p, uint32_t seed) {
  volatile uint32_t sink = 0;
  uint32_t rs = seed | 1u;
  uint64_t i  = 0;
  uint64_t spins;

  for (uint64_t r = 1; ; ++r) {

    spins = 0;
    while (g_round.load(std::memory_order_acquire) < r) {
      if (g_abort.load(std::memory_order_relaxed)) goto done;
      if (((++spins) & 4095u) == 0) std::this_thread::yield(); else cpu_relax();
    }

    for (uint64_t k = 0; k < ITERS_PER_ROUND; ++k) {

      ++i;

      // wait until the consumer completed the previous iteration
      spins = 0;
      while (p->cons_done.load(std::memory_order_relaxed) + 1 < i) {
        if (g_abort.load(std::memory_order_relaxed)) goto done;
        if (((++spins) & 4095u) == 0) std::this_thread::yield(); else cpu_relax();
      }

      p->gate.store(i, std::memory_order_relaxed);   // release the consumer

      // random 0..~250ns offset: sweeps the store across the waiter's window
      tiny_delay(xrand(rs) & 127u, &sink);

      p->seq.store(i, std::memory_order_relaxed);    // predicate = true
      if (i & 1u) p->nf->notify_one(); else p->nf->notify_all();

      p->prod_done.store(i, std::memory_order_release);
    }

    g_arrived.fetch_add(1, std::memory_order_acq_rel);
  }

done:
  g_finished.fetch_add(1, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// oracle: a committed waiter that is still parked although the predicate was
// published and the notification already completed.  Impossible for a correct
// implementation; confirmed by an extra rescue notification.
// ---------------------------------------------------------------------------
void check_stuck() {

  std::vector<uint64_t> cd1(g_P), pd1(g_P);
  std::vector<size_t>   nw1(g_P);

  for (int i = 0; i < g_P; ++i) {
    nw1[i] = g_pairs[i].nf->num_waiters();
    cd1[i] = g_pairs[i].cons_done.load(std::memory_order_seq_cst);
    pd1[i] = g_pairs[i].prod_done.load(std::memory_order_seq_cst);
  }

  std::this_thread::sleep_for(std::chrono::milliseconds(700));

  for (int i = 0; i < g_P; ++i) {
    size_t   nw2 = g_pairs[i].nf->num_waiters();
    uint64_t cd2 = g_pairs[i].cons_done.load(std::memory_order_seq_cst);
    uint64_t pd2 = g_pairs[i].prod_done.load(std::memory_order_seq_cst);

    bool frozen_parked =
      nw1[i] > 0 && nw2 > 0 &&
      cd1[i] == cd2 && pd1[i] == pd2 &&
      pd2 > cd2;                       // predicate set + notify() completed

    if (!frozen_parked) continue;

    std::fprintf(stderr,
      "suspect pair %d: cons_done=%llu cons_target=%llu prod_done=%llu "
      "committed_waiters=%zu\n", i,
      (unsigned long long)cd2,
      (unsigned long long)g_pairs[i].cons_target.load(std::memory_order_seq_cst),
      (unsigned long long)pd2, nw2);

    // confirmation: only an *extra* notification can free it if the previous
    // one was truly lost
    uint64_t before = cd2;
    g_pairs[i].nf->notify_all();
    auto t0 = clk::now();
    while (secs_since(t0) < 0.5) {
      if (g_pairs[i].cons_done.load(std::memory_order_seq_cst) > before) {
        fail("lost wakeup: waiter remained parked although the predicate had "
             "been published and notify() had already completed; an extra "
             "notification was required to release it");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return;   // examine at most one suspect per call (keeps runtime bounded)
  }
}

} // namespace

// ---------------------------------------------------------------------------

int main() {

  const double SOFT_LIMIT = 14.0;   // stop launching new rounds
  const double HARD_LIMIT = 18.0;   // bail out no matter what

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;
  int P = static_cast<int>(hc / 2);
  if (P < 2)  P = 2;
  if (P > 16) P = 16;

  g_P     = P;
  g_pairs = new Pair[P];            // intentionally leaked (never destroyed)
  for (int i = 0; i < P; ++i) {
    g_pairs[i].nf = new tf::NonblockingNotifier(1);
  }

  const int nthreads = 2 * P;

  std::fprintf(stderr, "pairs=%d threads=%d iters/round=%llu\n",
               P, nthreads, (unsigned long long)ITERS_PER_ROUND);

  for (int i = 0; i < P; ++i) {
    std::thread(consumer_fn, &g_pairs[i], 0x9E3779B9u + 7919u * (uint32_t)i).detach();
    std::thread(producer_fn, &g_pairs[i], 0x85EBCA6Bu + 6271u * (uint32_t)i).detach();
  }

  auto t_start = clk::now();

  for (uint64_t round = 1; ; ++round) {

    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)round);

    g_arrived.store(0, std::memory_order_relaxed);
    g_round.store(round, std::memory_order_release);

    auto t_round = clk::now();
    while (g_arrived.load(std::memory_order_acquire) < nthreads) {

      if (secs_since(t_start) > HARD_LIMIT) goto finish;

      if (secs_since(t_round) > 2.0) {
        check_stuck();               // may call fail()
        t_round = clk::now();
      }
      std::this_thread::sleep_for(std::chrono::microseconds(500));
    }

    if (secs_since(t_start) > SOFT_LIMIT) break;
  }

finish:
  // release everybody and leave; bounded so we can never hang
  g_abort.store(true, std::memory_order_release);
  {
    auto t0 = clk::now();
    while (g_finished.load(std::memory_order_acquire) < nthreads &&
           secs_since(t0) < 1.5) {
      for (int i = 0; i < g_P; ++i) g_pairs[i].nf->notify_all();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  std::fprintf(stderr, "no lost wakeup observed\n");
  std::fflush(stderr);
  std::_Exit(0);                      // detached threads may still be parked
  return 0;
}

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
// Test: lost-wakeup stress for tf::AtomicNotifier
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

constexpr size_t CLSZ = 128;         // conservative cache-line size

std::atomic<bool> g_reported{false};

// Only the first thread that sees a problem exits the process; the others
// simply stop working (the process is going away anyway).
void report_bug(const char* why) {
  if(!g_reported.exchange(true)) {
    fail(why);                       // noreturn
  }
  std::this_thread::sleep_for(std::chrono::seconds(15));
}

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) && defined(__GNUC__)
  asm volatile("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// very fine grained delay (~1-2 cycles per unit), used to sweep the offset
// between the two racing threads
inline void nop_delay(unsigned n) {
  for(unsigned i=0; i<n; ++i) {
#if defined(__GNUC__)
    asm volatile("" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
  }
}

struct PairCtx {
  alignas(CLSZ) std::atomic<uint32_t> ready{0};   // waiter -> notifier
  alignas(CLSZ) std::atomic<uint32_t> go{0};      // notifier -> waiter
  alignas(CLSZ) std::atomic<uint32_t> flag{0};    // the user predicate
  alignas(CLSZ) std::atomic<uint32_t> done{0};    // waiter -> notifier
  alignas(CLSZ) std::atomic<uint32_t> sink{0};    // keeps dummy loads alive
  alignas(CLSZ) tf::AtomicNotifier*  nf{nullptr};
  std::atomic<uint64_t>* buf{nullptr};            // store-buffer stuffing area
  size_t   nlines{0};
  uint64_t rng{0};
  char     pad[CLSZ];
};

// ---------------------------------------------------------------------------
// waiting side: exactly the documented usage pattern
// ---------------------------------------------------------------------------
void waiter_fn(PairCtx* s, uint32_t K) {
  tf::AtomicNotifier& nf = *s->nf;

  for(uint32_t i=1; i<=K; ++i) {

    // clear the predicate.  this also pulls the predicate's cache line into
    // this core in modified state => our later load of it is fast and the
    // notifier's store to it needs a slow RFO.
    s->flag.store(0, std::memory_order_relaxed);
    s->ready.store(i, std::memory_order_release);

    // tight spin (no pause) so that we react to `go` as fast as possible
    while(s->go.load(std::memory_order_acquire) != i) { }

    // ---------------- race window ----------------
    nf.prepare_wait(0);                              // state++ ; seq_cst fence
    if(s->flag.load(std::memory_order_relaxed)) {    // predicate visible?
      nf.cancel_wait(0);
    }
    else {
      nf.commit_wait(0);                             // may block forever (bug)
    }
    // ---------------------------------------------

    s->done.store(i, std::memory_order_release);
  }
}

// ---------------------------------------------------------------------------
// notifying side: predicate = true; notify_one()
// ---------------------------------------------------------------------------
void notifier_fn(PairCtx* s, uint32_t K) {
  tf::AtomicNotifier& nf = *s->nf;
  std::atomic<uint64_t>* const buf = s->buf;
  const size_t nl = s->nlines;
  uint64_t rng = s->rng;

  constexpr int NS = 10;                 // number of store-buffer stuffers
  std::atomic<uint64_t>* p[NS];

  for(uint32_t i=1; i<=K; ++i) {

    // wait until the waiter is armed for this iteration
    {
      const auto t0 = clk::now();
      unsigned spins = 0;
      while(s->ready.load(std::memory_order_acquire) != i) {
        cpu_relax();
        if((++spins & 0xFFFFu) == 0u) {
          if(clk::now() - t0 > std::chrono::seconds(6)) {
            report_bug("waiter never armed the next iteration: it is still "
                       "parked inside commit_wait() (lost wakeup)");
            return;
          }
        }
      }
    }

    // pre-compute the addresses of the cache-cold lines we will store to, so
    // that no arithmetic sits inside the race window
    for(int k=0; k<NS; ++k) {
      rng = rng * 6364136223846793005ull + 1442695040888963407ull;
      p[k] = buf + ((rng >> 17) % nl) * 16;
    }

    // sweep the relative timing of the two threads
    unsigned d;
    switch(i & 3u) {
      case 0:  d = 0u;                                break;  // best offset
      case 1:  d = static_cast<unsigned>((i >> 2) % 64u);  break;
      case 2:  d = static_cast<unsigned>(rng % 256u);      break;
      default: d = static_cast<unsigned>((i >> 2) % 24u);  break;
    }

    // release the waiter
    s->go.store(i, std::memory_order_release);

    // warm `_state` into this core's cache so that the relaxed load inside
    // notify_one() is an L1 hit and therefore happens as early as possible
    if(nf.num_waiters() == static_cast<size_t>(0xFFFFFFFFu)) {
      s->sink.store(1, std::memory_order_relaxed);
    }

    nop_delay(d);

    // stuff the store buffer with cache-missing stores so that the predicate
    // store below stays invisible to the waiter for a few hundred cycles
    for(int k=0; k<NS; ++k) {
      p[k]->store(i, std::memory_order_relaxed);
    }
    std::atomic_signal_fence(std::memory_order_seq_cst);   // compiler only

    // predicate = true; notify.  A correct notify_one() must place a seq_cst
    // fence between these two, otherwise the wakeup can be lost.
    s->flag.store(1, std::memory_order_relaxed);
    nf.notify_one();

    // the waiter must make progress: either it saw the predicate, or it was
    // woken by the epoch bump
    {
      const auto t0 = clk::now();
      unsigned spins = 0;
      while(s->done.load(std::memory_order_acquire) != i) {
        cpu_relax();
        if((++spins & 0x3FFFu) == 0u) {
          if(clk::now() - t0 > std::chrono::milliseconds(2500)) {
            // rescue: notify_all() has the correct fence, so if this releases
            // the waiter it was definitely parked with the predicate set.
            nf.notify_all();
            const auto t1 = clk::now();
            while(s->done.load(std::memory_order_acquire) != i) {
              if(clk::now() - t1 > std::chrono::milliseconds(500)) break;
              cpu_relax();
            }
            report_bug("waiter stayed blocked in commit_wait() although the "
                       "predicate was set before notify_one() (lost wakeup)");
            return;
          }
        }
      }
    }
  }

  s->rng = rng;
}

} // namespace

int main() {

  const auto  t_start = clk::now();
  const auto  budget  = std::chrono::milliseconds(15000);

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;

  size_t P = 1;                                   // number of (waiter,notifier) pairs
  if(hw >= 6) {
    P = std::min<size_t>(4, static_cast<size_t>((hw - 2) / 2));
    if(P == 0) P = 1;
  }

  const size_t NW = (size_t(8) << 20) / sizeof(uint64_t);   // 8 MB per pair

  std::vector<PairCtx*> ctx(P);
  for(size_t p=0; p<P; ++p) {
    ctx[p] = new PairCtx();
    ctx[p]->buf     = new std::atomic<uint64_t>[NW]();
    ctx[p]->nlines  = NW / 16;                              // 128-byte lines
    ctx[p]->rng     = 0x9E3779B97F4A7C15ull * (p + 1) + 12345ull;
  }

  const uint32_t K     = 5000;      // iterations per round
  const int      MAXR  = 1000;      // hard cap on rounds

  std::fprintf(stderr, "pairs=%zu iterations/round=%u\n", P, K);

  for(int r=1; r<=MAXR; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    for(size_t p=0; p<P; ++p) {
      // leaked on purpose: the destructor asserts on a non-zero waiter count,
      // which would mask our own diagnostic if a waiter is stuck.
      ctx[p]->nf = new tf::AtomicNotifier(1);
      ctx[p]->ready.store(0, std::memory_order_relaxed);
      ctx[p]->go.store(0, std::memory_order_relaxed);
      ctx[p]->flag.store(0, std::memory_order_relaxed);
      ctx[p]->done.store(0, std::memory_order_relaxed);
      std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    std::vector<std::thread> th;
    th.reserve(2 * P);
    for(size_t p=0; p<P; ++p) {
      th.emplace_back(waiter_fn,   ctx[p], K);
      th.emplace_back(notifier_fn, ctx[p], K);
    }
    for(auto& t : th) {
      t.join();
    }

    for(size_t p=0; p<P; ++p) {
      if(ctx[p]->nf->num_waiters() != 0) {
        report_bug("waiter count is non-zero after every wait completed");
      }
    }

    if(clk::now() - t_start > budget) {
      std::fprintf(stderr, "time budget reached after %d rounds\n", r);
      break;
    }
  }

  std::fprintf(stderr, "no lost wakeup observed\n");
  return 0;
}

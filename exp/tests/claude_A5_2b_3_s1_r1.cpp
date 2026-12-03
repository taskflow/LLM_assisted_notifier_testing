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

#include <cstdint>
#include <cstddef>

// ---------------------------------------------------------------------------

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// pure register spin, no shared memory traffic
static inline unsigned spin_cycles(unsigned n, unsigned s) {
  for(unsigned i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
  }
  return s;
}

static volatile size_t   g_warm = 0;
static volatile unsigned g_sink = 0;

// Fill the store buffer with stores that miss all caches.  Because x86 commits
// stores in FIFO order, the predicate store issued *after* this sequence stays
// invisible to the other core for a few hundred nanoseconds, while a *load*
// issued after it may execute immediately (StoreLoad reordering).  That is
// precisely the window a missing seq_cst fence in notify_one() exposes.
static inline unsigned clog_sb(volatile unsigned char* buf, size_t mask,
                               unsigned rng, unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    rng = rng * 1664525u + 1013904223u;
    size_t off = (static_cast<size_t>(rng) & mask) & ~static_cast<size_t>(63);
    buf[off] = static_cast<unsigned char>(rng >> 24);
  }
  return rng;
}

struct Shared {
  alignas(128) std::atomic<uint32_t> go{0};
  alignas(128) std::atomic<uint32_t> pred{0};
               std::atomic<uint32_t> scratch{0};   // same cache line as pred
  alignas(128) std::atomic<uint32_t> done{0};
  alignas(128) std::atomic<uint32_t> stop{0};
  alignas(128) char tail[128]{};
};

int main() {

  using clk = std::chrono::steady_clock;

  const auto tstart = clk::now();
  const auto tlimit = std::chrono::milliseconds(15000);

  const size_t BUFSZ = static_cast<size_t>(32) << 20;   // 32 MB, pre-touched
  std::vector<unsigned char> bufv(BUFSZ, 1u);
  volatile unsigned char* buf = bufv.data();
  const size_t bufmask = BUFSZ - 1;

  const uint32_t ITERS = 3000;   // race attempts per round

  static const unsigned clogtab[6]   = {16, 24, 8, 32, 4, 12};
  static const unsigned dnmasktab[4] = {7, 31, 1, 127};
  static const unsigned dwmasktab[3] = {0, 3, 15};

  for(uint32_t round = 1; ; ++round) {

    if(clk::now() - tstart > tlimit) break;

    std::fprintf(stderr, "ROUND %u\n", round);

    const unsigned nclog   = clogtab[round % 6];
    const unsigned dn_mask = dnmasktab[(round / 6) % 4];
    const unsigned dw_mask = dwmasktab[(round / 2) % 3];
    const bool use_scratch = ((round / 3) % 2) == 0;
    const size_t  nsize    = (round % 2) ? size_t(2) : size_t(1);
    const bool    use_n    = (round % 2) == 1;   // notify_n(1) -> notify_one

    Shared s;
    tf::AtomicNotifier ec(nsize);

    // ----------------------------------------------------------------- waiter
    std::thread wt([&]{
      unsigned rng = 2654435761u * round + 12345u;
      for(uint32_t it = 1; it <= ITERS; ++it) {

        uint32_t spins = 0;
        while(s.go.load(std::memory_order_acquire) != it) {
          if(s.stop.load(std::memory_order_relaxed)) { g_sink = rng; return; }
          cpu_relax();
          if(++spins >= 50000u) { spins = 0; std::this_thread::yield(); }
        }

        // make the predicate's cache line dirty on this core so that the
        // notifier's store to it has to wait for ownership
        if(use_scratch) s.scratch.store(it, std::memory_order_relaxed);

        rng = rng * 1664525u + 1013904223u;
        rng = spin_cycles((rng >> 13) & dw_mask, rng);

        // canonical waiting protocol; predicate accessed *relaxed*, all the
        // ordering has to be provided by prepare_wait()/notify_one()
        if(s.pred.load(std::memory_order_relaxed) == 0u) {
          ec.prepare_wait(0);
          if(s.pred.load(std::memory_order_relaxed) != 0u) {
            ec.cancel_wait(0);
          }
          else {
            ec.commit_wait(0);
          }
        }

        s.done.store(it, std::memory_order_release);
      }
      g_sink = rng;
    });

    // --------------------------------------------------------------- notifier
    bool     stuck    = false;
    uint32_t stuck_it = 0;
    unsigned rng2     = 1103515245u * round + 7u;

    for(uint32_t it = 1; it <= ITERS; ++it) {

      if((it & 63u) == 0u && clk::now() - tstart > tlimit) break;

      s.pred.store(0, std::memory_order_relaxed);

      // pull _state into this core's cache so the load inside notify_one()
      // can retire early (it must not be delayed by a cache miss)
      g_warm = ec.num_waiters();
      std::atomic_signal_fence(std::memory_order_seq_cst);

      s.go.store(it, std::memory_order_release);          // rendezvous

      rng2 = rng2 * 1664525u + 1013904223u;
      rng2 = spin_cycles((rng2 >> 13) & dn_mask, rng2);   // slide the phase

      rng2 = clog_sb(buf, bufmask, rng2, nclog);          // widen StoreLoad gap
      std::atomic_signal_fence(std::memory_order_seq_cst);

      s.pred.store(1, std::memory_order_relaxed);         // predicate = true
      if(use_n) ec.notify_n(1);
      else      ec.notify_one();

      uint32_t spins = 0;
      bool slow = false;
      while(s.done.load(std::memory_order_acquire) != it) {
        cpu_relax();
        if(++spins >= 30000u) { slow = true; break; }
      }
      if(slow) {
        auto dl = clk::now() + std::chrono::milliseconds(1000);
        while(s.done.load(std::memory_order_acquire) != it) {
          if(clk::now() > dl) { stuck = true; stuck_it = it; break; }
          std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
      }
      if(stuck) break;

      if(ec.num_waiters() != 0) {
        s.stop.store(1, std::memory_order_release);
        ec.notify_all();
        fail("waiter bookkeeping mismatch: num_waiters() != 0 although the "
             "waiter had completed prepare_wait/cancel_wait/commit_wait");
      }
    }

    s.stop.store(1, std::memory_order_release);

    if(stuck) {
      // a correct notifier cannot need extra notifications here
      auto rdl = clk::now() + std::chrono::milliseconds(1500);
      while(s.done.load(std::memory_order_acquire) != stuck_it &&
            clk::now() < rdl) {
        ec.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      if(s.done.load(std::memory_order_acquire) == stuck_it) {
        fail("lost wakeup: the waiter stayed blocked in commit_wait although "
             "notify_one() was issued after the predicate had been set "
             "(missing StoreLoad ordering between predicate store and the "
             "_state load in notify_one); only a later notify_all() freed it");
      }
      fail("the waiter never returned from commit_wait, even after repeated "
           "notify_all() (lost wakeup in the prepare_wait/commit_wait window)");
    }

    wt.join();

    if(ec.size() != nsize) {
      fail("notifier size changed unexpectedly");
    }
    if(ec.num_waiters() != 0) {
      fail("waiter count was not restored to zero at the end of the round");
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

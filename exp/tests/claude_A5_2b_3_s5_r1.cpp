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
#include <cstddef>

using clk = std::chrono::steady_clock;

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------
static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

// very fine-grained delay (a few cycles per unit) used to sweep the race window
static inline void spin_delay(unsigned n) {
  static thread_local volatile unsigned sink = 0;
  for(unsigned k = 0; k < n; ++k) {
    sink = sink + 1u;
  }
}

// ---------------------------------------------------------------------------
// One (waiter, notifier) pair, everything on its own cache lines.
// ---------------------------------------------------------------------------
struct Pair {
  alignas(128) tf::AtomicNotifier ec;              // _state lives here
  alignas(128) std::atomic<unsigned> touch{0};     // same line as predicate
               std::atomic<int>      predicate{0};
  alignas(128) std::atomic<unsigned> barrier{0};
  alignas(128) std::atomic<unsigned> progress{0};
  alignas(128) std::atomic<int>      abort_flag{0};
  alignas(128) std::atomic<int>      failed{0};
  alignas(128) std::atomic<unsigned> fail_iter{0};

  Pair() : ec(2) {}
};

// two-thread barrier; returns false if the partner has given up
static bool barrier_wait(Pair& p, unsigned target) {
  p.barrier.fetch_add(1u, std::memory_order_acq_rel);
  for(;;) {
    if(p.barrier.load(std::memory_order_acquire) >= target) return true;
    if(p.abort_flag.load(std::memory_order_relaxed))        return false;
    cpu_relax();
  }
}

// ---------------------------------------------------------------------------
// waiter: the canonical prepare_wait / check / commit_wait|cancel_wait usage
// ---------------------------------------------------------------------------
static void waiter_fn(Pair* pp, unsigned iters, unsigned rseed) {
  Pair& p = *pp;
  for(unsigned i = 0; i < iters; ++i) {
    if(!barrier_wait(p, 2u * (i + 1u))) break;

    const unsigned d = ((i / 2u) + 31u * rseed) % 192u;
    if(i & 1u) spin_delay(d);            // sweep the window from this side

    // keep the predicate's cache line hot (modified) in this core: this makes
    // the notifier's plain store to the predicate stall in its store buffer.
    p.touch.store(i, std::memory_order_relaxed);

    if(p.predicate.load(std::memory_order_acquire) == 0) {
      p.ec.prepare_wait(0);
      if(p.predicate.load(std::memory_order_acquire) != 0) {
        p.ec.cancel_wait(0);
      }
      else {
        p.ec.commit_wait(0);             // must not block forever
      }
    }
    p.progress.store(i + 1u, std::memory_order_release);
  }
  p.abort_flag.store(1, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// notifier: predicate = true (plain store!) then notify
// ---------------------------------------------------------------------------
static void notifier_fn(Pair* pp, unsigned iters, unsigned rseed) {
  Pair& p = *pp;
  for(unsigned i = 0; i < iters; ++i) {
    if(!barrier_wait(p, 2u * (i + 1u))) break;

    const unsigned d = ((i / 2u) + 31u * rseed) % 192u;
    if((i & 1u) == 0u) spin_delay(d);    // sweep the window from this side

    // warm this core's copy of the notifier state line; a correct
    // implementation must still not miss the waiter (its seq_cst fence
    // orders the predicate store before the state load).
    volatile size_t warm = p.ec.num_waiters(); (void)warm;

    p.predicate.store(1, std::memory_order_release);   // plain store, no RMW
    if(i & 2u) p.ec.notify_one();
    else       p.ec.notify_n(1);                       // -> notify_one (size 2)

    // the waiter must finish this iteration
    auto  t0    = clk::now();
    unsigned spins = 0;
    bool  stuck = false;
    while(p.progress.load(std::memory_order_acquire) < i + 1u) {
      if(++spins >= 4096u) {
        spins = 0;
        if(clk::now() - t0 > std::chrono::milliseconds(2500)) { stuck = true; break; }
        std::this_thread::yield();
      }
      cpu_relax();
    }

    if(stuck) {
      p.fail_iter.store(i, std::memory_order_relaxed);
      p.failed.store(1, std::memory_order_release);
      // rescue the blocked waiter so that the process can terminate cleanly
      auto t1 = clk::now();
      while(p.progress.load(std::memory_order_acquire) < i + 1u) {
        p.ec.notify_all();
        if(clk::now() - t1 > std::chrono::seconds(3)) {
          p.abort_flag.store(1, std::memory_order_release);
          fail("lost wakeup: waiter stayed blocked between prepare_wait and "
               "commit_wait although the predicate was published before "
               "notify_one (waiter could not even be rescued)");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      break;
    }

    p.predicate.store(0, std::memory_order_release);   // safe: waiter is done
  }
  p.abort_flag.store(1, std::memory_order_release);
}

// ---------------------------------------------------------------------------
int main() {
  const auto t_begin = clk::now();

  const unsigned hc = std::thread::hardware_concurrency();
  const size_t   P  = (hc >= 8) ? 4u : ((hc >= 4) ? 2u : 1u);
  const unsigned ITERS = 20000;

  for(int r = 0; r < 100000; ++r) {
    if(clk::now() - t_begin > std::chrono::seconds(14)) break;

    std::fprintf(stderr, "ROUND %d\n", r);

    std::vector<std::unique_ptr<Pair>> pairs;
    pairs.reserve(P);
    for(size_t k = 0; k < P; ++k) pairs.emplace_back(new Pair());

    std::vector<std::thread> th;
    th.reserve(2 * P);
    for(size_t k = 0; k < P; ++k) {
      const unsigned seed = static_cast<unsigned>(r) * 7u + static_cast<unsigned>(k);
      th.emplace_back(waiter_fn,   pairs[k].get(), ITERS, seed);
      th.emplace_back(notifier_fn, pairs[k].get(), ITERS, seed);
    }
    for(auto& t : th) t.join();

    for(auto& up : pairs) {
      if(up->failed.load(std::memory_order_acquire)) {
        std::fprintf(stderr, "(failure in ROUND %d, iteration %u)\n",
                     r, up->fail_iter.load(std::memory_order_relaxed));
        fail("lost wakeup: notify_one issued after the predicate store did not "
             "release a waiter sitting between prepare_wait and commit_wait");
      }
      if(up->ec.num_waiters() != 0) {
        std::fprintf(stderr, "(failure in ROUND %d)\n", r);
        fail("waiter count was not restored to zero");
      }
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

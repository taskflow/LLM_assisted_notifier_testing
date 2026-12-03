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

using namespace std::chrono;

// ---------------------------------------------------------------------------
// Dekker-window stress for AtomicNotifier.
//
// waiter:   [store _state]  fence(seq_cst)  [load pred]
// notifier: [store pred]    fence(seq_cst)  [load _state]
//
// If the waiter's fence is weaker than seq_cst, its relaxed RMW may still be
// sitting in the store buffer while its (already executed) predicate load
// returns the stale value 0 -> the notifier sees no waiter, skips the epoch
// bump, and the waiter parks forever in commit_wait().
//
// To hit that window the region between prepare_wait() and the predicate
// re-check must contain NOTHING, the notifier's store must be swept across the
// waiter's prepare_wait() with fine granularity, and the store buffer of the
// waiter should be busy so that the increment drains late.
// ---------------------------------------------------------------------------

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// ~1-2 cycles per unit: fine enough to scan the nanosecond-wide race window.
static inline void tiny_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    __asm__ __volatile__("" ::: "memory");
  }
}

static inline uint64_t splitmix(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  uint64_t z = x;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

struct alignas(128) Padded {
  std::atomic<uint64_t> v{0};
  char pad[128 - sizeof(std::atomic<uint64_t>)];
};

static Padded g_pred;    // the user predicate
static Padded g_go;      // iteration id published by main
static Padded g_done;    // waiters that completed the protocol
static Padded g_stop;

static tf::AtomicNotifier* g_nf = nullptr;   // intentionally leaked
static unsigned g_nw = 4;

static constexpr size_t NSL = (size_t(1) << 19);   // 4 MB of uint64 per thread

static void waiter_fn(unsigned id) {

  volatile uint64_t* buf =
    static_cast<volatile uint64_t*>(std::malloc(NSL * sizeof(uint64_t)));
  if(buf) {
    for(size_t i = 0; i < NSL; i += 8) buf[i] = 1;   // fault the pages in
  }

  uint64_t k = 0;

  for(;;) {

    // --- wait for the next iteration -------------------------------------
    for(;;) {
      uint64_t g = g_go.v.load(std::memory_order_acquire);
      if(g != k) { k = g; break; }
      if(g_stop.v.load(std::memory_order_relaxed)) {
        if(buf) std::free((void*)buf);
        return;
      }
      cpu_relax();
    }

    const uint64_t h = splitmix(k * 1000003ull + id * 7919ull);

    // per-thread offset so that one iteration samples several alignments
    tiny_delay((unsigned)(h & 63u) + id * 23u);

    // half of the iterations: keep the store buffer busy so the relaxed RMW
    // of prepare_wait() drains late (widens the window on weak memory models)
    if(buf && (h & (1ull << 40))) {
      size_t off = (size_t)((h >> 41) & (NSL - 1));
      for(unsigned j = 0; j < 8; ++j) {
        buf[(off + j * 5609u) & (NSL - 1)] = k;   // ~44 KB stride -> misses
      }
    }

    // --- the protocol: NOTHING between prepare_wait and the re-check ------
    if(g_pred.v.load(std::memory_order_relaxed) == 0) {
      g_nf->prepare_wait(id);
      if(g_pred.v.load(std::memory_order_relaxed) != 0) {
        g_nf->cancel_wait(id);
      }
      else {
        g_nf->commit_wait(id);       // must not block forever
      }
    }

    g_done.v.fetch_add(1, std::memory_order_release);
  }
}

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  g_nw = (hc >= 5) ? 4u : ((hc >= 3) ? (hc - 1) : 2u);

  // never destroyed: exiting through fail() while a waiter is still parked
  // must not trip the destructor assertion
  g_nf = new tf::AtomicNotifier(g_nw);

  std::vector<std::thread> ts;
  ts.reserve(g_nw);
  for(unsigned i = 0; i < g_nw; ++i) ts.emplace_back(waiter_fn, i);

  const auto t0     = steady_clock::now();
  const auto budget = seconds(15);

  uint64_t iter  = 0;
  unsigned round = 0;

  for(;;) {

    ++round;
    std::fprintf(stderr, "ROUND %u\n", round);

    for(unsigned it = 0; it < 1024; ++it) {

      ++iter;

      g_pred.v.store(0, std::memory_order_relaxed);
      g_done.v.store(0, std::memory_order_relaxed);

      // release every waiter into this iteration
      g_go.v.store(iter, std::memory_order_release);

      // systematic sweep of the notification offset across the waiters'
      // prepare_wait(), plus a little jitter; rarely a very late notify so
      // the real parking path is exercised too
      uint64_t h = splitmix(iter);
      unsigned d = (unsigned)(iter % 701) + (unsigned)(h & 31u);
      if((iter & 1023u) == 0) d += 4000u;
      tiny_delay(d);

      g_pred.v.store(1, std::memory_order_relaxed);
      g_nf->notify_all();

      // every waiter must leave the protocol
      const auto dl = steady_clock::now() + milliseconds(3000);
      unsigned spins = 0;
      while(g_done.v.load(std::memory_order_acquire) != g_nw) {
        if(++spins < 4096) { cpu_relax(); continue; }
        spins = 0;
        if(steady_clock::now() > dl) {
          bool rescued = false;
          for(int i = 0; i < 180 && !rescued; ++i) {
            g_nf->notify_all();
            std::this_thread::sleep_for(milliseconds(5));
            rescued = (g_done.v.load(std::memory_order_acquire) == g_nw);
          }
          std::fprintf(stderr,
            "stuck at iteration %llu (done=%llu of %u, num_waiters=%zu)\n",
            (unsigned long long)iter,
            (unsigned long long)g_done.v.load(std::memory_order_relaxed),
            g_nw, g_nf->num_waiters());
          if(rescued) {
            fail("lost wakeup: a waiter stayed parked in commit_wait() although "
                 "the predicate was stored before notify_all() was issued "
                 "(only extra notifications released it)");
          }
          fail("deadlock: a waiter never returned from commit_wait() even after "
               "the predicate was set and notify_all() was called repeatedly");
        }
        std::this_thread::yield();
      }

      if(g_pred.v.load(std::memory_order_relaxed) != 1) {
        fail("predicate corrupted during iteration");
      }

      size_t nw = g_nf->num_waiters();
      if(nw != 0) {
        std::fprintf(stderr, "num_waiters() == %zu\n", nw);
        fail("waiter bookkeeping corrupted: num_waiters() != 0 after every "
             "waiter finished the prepare_wait/commit_wait protocol");
      }
    }

    if(steady_clock::now() - t0 >= budget) break;
  }

  g_stop.v.store(1, std::memory_order_release);
  for(auto& t : ts) t.join();

  std::fprintf(stderr,
    "completed %u rounds / %llu iterations without detecting a bug\n",
    round, (unsigned long long)iter);
  return 0;
}

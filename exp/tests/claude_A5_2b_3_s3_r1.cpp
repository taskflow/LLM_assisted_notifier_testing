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
// Targeted test for the Dekker handshake of AtomicNotifier.
//
//   waiter:    _state += 1 ; <fence> ; read predicate
//   notifier:  predicate = 1 ; <fence> ; read _state
//
// If the notifier's fence is not seq_cst, its predicate store may still be in
// the store buffer while it reads _state == 0 waiters, and the waiter may read
// predicate == 0 after having registered  ->  the waiter blocks forever.
//
// To catch that we must (a) use the canonical wait protocol, (b) NOT tell the
// notifier that the waiter has registered, and (c) make the window huge by
// keeping the predicate's cache line hot in another core.
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static constexpr size_t NW = 4;            // notifier capacity ( >1 so that
                                           // notify_n(1) routes to notify_one )
static tf::AtomicNotifier* g_nf = nullptr; // leaked on purpose

// --- tiny portable delay / relax -------------------------------------------
static inline void delay_loop(unsigned n) {
  static thread_local volatile unsigned sink = 0;
  for(unsigned i = 0; i < n; ++i) {
    sink = sink + i;                      // volatile: survives -O2
  }
}

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  delay_loop(1);
#endif
}

// --- shared state -----------------------------------------------------------
// predicate and the hammer word intentionally share one cache line
struct alignas(128) Cell {
  std::atomic<unsigned> pred  {0};
  std::atomic<unsigned> hammer{0};
};
static Cell g_cell;

alignas(128) static std::atomic<unsigned long long> g_start {0};
alignas(128) static std::atomic<unsigned long long> g_ready {0};
alignas(128) static std::atomic<unsigned long long> g_done  {0};
alignas(128) static std::atomic<bool> g_stop      {false};
alignas(128) static std::atomic<bool> g_hammer_on {true};
alignas(128) static std::atomic<unsigned long long> g_iters {0};

// --- the waiter: canonical prepare/check/commit protocol --------------------
static void waiter_main() {
  unsigned rng = 2463534242u;
  unsigned long long it = 0;

  for(;;) {
    ++it;
    for(;;) {
      if(g_start.load(std::memory_order_acquire) == it) break;
      if(g_stop.load(std::memory_order_relaxed))        return;
      cpu_relax();
    }

    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    const unsigned wd = (((rng >> 3) & 7u) == 0u) ? ((rng >> 8) % 600u)
                                                  : ((rng >> 8) %  96u);

    // tell the notifier only that the *iteration* started; nothing about the
    // waiter count -- the notifier must discover it through _state itself.
    g_ready.store(it, std::memory_order_release);

    delay_loop(wd);

    if(g_cell.pred.load(std::memory_order_acquire) == 0u) {
      g_nf->prepare_wait(0);
      if(g_cell.pred.load(std::memory_order_acquire) != 0u) {
        g_nf->cancel_wait(0);
      }
      else {
        g_nf->commit_wait(0);     // must return: a notify follows the store
      }
    }

    g_done.store(it, std::memory_order_release);
  }
}

// --- keeps the predicate's cache line away from the notifier ----------------
static void hammer_main() {
  unsigned v = 0;
  while(!g_stop.load(std::memory_order_relaxed)) {
    if(g_hammer_on.load(std::memory_order_relaxed)) {
      for(int i = 0; i < 8; ++i) {
        g_cell.hammer.store(++v, std::memory_order_relaxed);
      }
      cpu_relax();
    }
    else {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
}

// --- one racy iteration, driven from the main (notifier) thread -------------
static void do_iteration(unsigned long long it, unsigned nd, int kind) {

  g_cell.pred.store(0u, std::memory_order_relaxed);
  g_start.store(it, std::memory_order_release);   // also publishes pred == 0

  // wait until the waiter entered this iteration (bounded)
  {
    unsigned spins = 0;
    const auto dl = clk::now() + std::chrono::seconds(3);
    while(g_ready.load(std::memory_order_acquire) != it) {
      cpu_relax();
      if(((++spins) & 0xFFFFu) == 0u && clk::now() > dl) {
        fail("internal: waiter thread did not enter the iteration (stall)");
      }
    }
  }

  delay_loop(nd);                 // slide the notify into the racy window

  // ---- the Dekker handshake, notifier side --------------------------------
  g_cell.pred.store(1u, std::memory_order_release);
  if(kind == 0) g_nf->notify_one();
  else          g_nf->notify_n(1);
  // -------------------------------------------------------------------------

  const auto t0 = clk::now();
  unsigned spins = 0;
  while(g_done.load(std::memory_order_acquire) != it) {
    cpu_relax();
    if(((++spins) & 0x3FFFu) == 0u) {
      if(clk::now() - t0 > std::chrono::milliseconds(1500)) {
        const size_t nw = g_nf->num_waiters();
        // rescue the (presumably) blocked waiter so that we can report cleanly
        const auto rdl = clk::now() + std::chrono::seconds(2);
        while(g_done.load(std::memory_order_acquire) != it && clk::now() < rdl) {
          g_nf->notify_all();
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        g_stop.store(true, std::memory_order_relaxed);
        if(nw != 0) {
          fail("lost wake-up: notify_one()/notify_n() issued after the "
               "predicate store did not observe the waiter registered by "
               "prepare_wait() (missing seq_cst fence in notify_one: the "
               "predicate store was still buffered when _state was read), "
               "waiter stayed blocked in commit_wait()");
        }
        fail("waiter did not make progress for 1.5s after a notify although "
             "the predicate was already set (lost wake-up)");
      }
    }
  }
}

int main() {

  g_nf = new tf::AtomicNotifier(NW);   // leaked: never run ~AtomicNotifier()

  std::thread waiter(waiter_main);
  std::thread hammer(hammer_main);

  const auto deadline = clk::now() + std::chrono::seconds(17);

  unsigned long long it  = 0;
  unsigned           rng = 88172645u;

  for(int round = 1; round <= 600; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    if(clk::now() >= deadline) break;

    g_hammer_on.store((round % 4) != 3, std::memory_order_relaxed);

    const int      kind = ((round % 5) == 4) ? 1 : 0;   // notify_n(1) vs one
    const unsigned base = (unsigned)((round * 17) % 512);
    const auto     rend = clk::now() + std::chrono::milliseconds(24);

    for(int k = 0; k < 400000; ++k) {

      if((k & 0x3F) == 0 && clk::now() >= rend) break;

      ++it;
      rng = rng * 1664525u + 1013904223u;

      unsigned nd;
      switch(round % 3) {
        case 0:  nd = (rng >> 8) % 1000u;        break;  // wide random
        case 1:  nd = (rng >> 8) %   32u;        break;  // notifier first
        default: nd = base + ((rng >> 8) % 16u); break;  // swept
      }

      do_iteration(it, nd, kind);
    }

    g_iters.store(it, std::memory_order_relaxed);

    if(g_nf->num_waiters() != 0) {
      g_stop.store(true, std::memory_order_relaxed);
      fail("waiter count not restored to 0 at the end of a round "
           "(prepare_wait / commit_wait / cancel_wait leaked a waiter)");
    }
  }

  // shut down cleanly
  g_stop.store(true, std::memory_order_relaxed);
  g_start.fetch_add(1, std::memory_order_release);   // unblock the spin
  waiter.join();
  hammer.join();

  if(g_nf->num_waiters() != 0) {
    fail("waiter count not restored to 0 after all waits completed");
  }

  std::fprintf(stderr, "iterations: %llu\n",
               (unsigned long long)g_iters.load(std::memory_order_relaxed));
  std::fprintf(stderr, "no bug found\n");
  return 0;
}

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
// test below
// ---------------------------------------------------------------------------

#include <cstdint>
#include <algorithm>

using clk = std::chrono::steady_clock;

static inline double ms_since(clk::time_point t) {
  return std::chrono::duration<double, std::milli>(clk::now() - t).count();
}

#if defined(__GNUC__) || defined(__clang__)
  #define TF_TEST_BARRIER() __asm__ __volatile__("" ::: "memory")
#else
  #define TF_TEST_BARRIER() std::atomic_signal_fence(std::memory_order_seq_cst)
#endif

// very fine grained delay (~1-2 cycles per iteration), used to sweep the
// relative arrival phase of the two racing threads
static inline void tiny_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) { TF_TEST_BARRIER(); }
}

static inline uint32_t mix64(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return static_cast<uint32_t>(x);
}

static inline unsigned delay_waiter(uint64_t a)   { return mix64(2*a + 0) & 255u; }
static inline unsigned delay_notifier(uint64_t a) { return mix64(2*a + 1) & 255u; }

// one independent Dekker race: 1 waiter thread, 1 notifier thread, 1 notifier
struct alignas(128) Pair {
  tf::AtomicNotifier* nf {nullptr};
  alignas(128) std::atomic<unsigned> pred      {0};  // the user predicate
  alignas(128) std::atomic<uint64_t> w_arrive  {0};  // rendezvous (waiter)
  alignas(128) std::atomic<uint64_t> n_arrive  {0};  // rendezvous (notifier)
  alignas(128) std::atomic<uint64_t> w_done    {0};  // attempts finished by waiter
  alignas(128) std::atomic<unsigned> w_in_wait {0};  // waiter is inside commit_wait
  alignas(128) std::atomic<uint64_t> blocked   {0};  // # times commit_wait entered
  alignas(128) std::atomic<uint64_t> attempts  {0};
  alignas(128) char pad[128];
};

static std::atomic<uint64_t> g_go   {0};   // current round number
static std::atomic<int>      g_done {0};   // threads that finished the round
static std::atomic<int>      g_quit {0};
static std::atomic<uint64_t> g_sink {0};

static constexpr int    ATTEMPTS_PER_ROUND = 500;
static constexpr double TIME_BUDGET_MS     = 15000.0;

// returns false when the test is shutting down
static bool wait_for_go(uint64_t r) {
  for(unsigned s = 0; ; ++s) {
    if(g_quit.load(std::memory_order_relaxed)) return false;
    if(g_go.load(std::memory_order_acquire) >= r) return true;
    if(s < 4000) tiny_delay(64);
    else std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

// ---------------------------------------------------------------------------
// the waiting side (documented usage pattern)
// ---------------------------------------------------------------------------
static void waiter_fn(Pair* p) {
  uint64_t a = 0;
  for(uint64_t r = 1; ; ++r) {
    if(!wait_for_go(r)) return;
    for(int k = 0; k < ATTEMPTS_PER_ROUND; ++k) {
      ++a;
      const unsigned d = delay_waiter(a);          // compute before rendezvous

      p->w_arrive.store(a, std::memory_order_seq_cst);
      while(p->n_arrive.load(std::memory_order_seq_cst) < a) { tiny_delay(1); }

      tiny_delay(d);

      // ---- canonical wait protocol ----
      if(p->pred.load(std::memory_order_acquire) == 0) {
        p->nf->prepare_wait(0);
        if(p->pred.load(std::memory_order_acquire) != 0) {
          p->nf->cancel_wait(0);
        }
        else {
          p->w_in_wait.store(1, std::memory_order_relaxed);
          p->blocked.fetch_add(1, std::memory_order_relaxed);
          p->nf->commit_wait(0);                   // <-- may be lost forever
          p->w_in_wait.store(0, std::memory_order_relaxed);
        }
      }
      // ---------------------------------

      p->attempts.fetch_add(1, std::memory_order_relaxed);
      p->pred.store(0, std::memory_order_relaxed); // reset for next attempt
      p->w_done.store(a, std::memory_order_release);
    }
    g_done.fetch_add(1, std::memory_order_acq_rel);
  }
}

// ---------------------------------------------------------------------------
// the notifying side (documented usage pattern)
// ---------------------------------------------------------------------------
static void notifier_fn(Pair* p) {
  uint64_t a = 0;
  uint64_t sink = 0;
  for(uint64_t r = 1; ; ++r) {
    if(!wait_for_go(r)) {
      g_sink.fetch_add(sink, std::memory_order_relaxed);
      return;
    }
    for(int k = 0; k < ATTEMPTS_PER_ROUND; ++k) {
      ++a;
      const unsigned d = delay_notifier(a);        // compute before rendezvous

      p->n_arrive.store(a, std::memory_order_seq_cst);
      while(p->w_arrive.load(std::memory_order_seq_cst) < a) { tiny_delay(1); }

      tiny_delay(d);

      // warm the _state cache line into this core (Shared) so that the
      // relaxed load inside notify_one() is fast and likely reads the
      // pre-increment value; a seq_cst fence would forbid that reordering.
      sink += p->nf->num_waiters();

      p->pred.store(1, std::memory_order_release); // predicate = true
      p->nf->notify_one();                         // notify

      // wait until the waiter completed this attempt
      for(unsigned s = 0; p->w_done.load(std::memory_order_acquire) < a; ++s) {
        if(g_quit.load(std::memory_order_relaxed)) {
          g_sink.fetch_add(sink, std::memory_order_relaxed);
          return;
        }
        if(s < 4000) tiny_delay(16);
        else std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    }
    g_done.fetch_add(1, std::memory_order_acq_rel);
  }
}

// ---------------------------------------------------------------------------
// stall analysis: either returns (progress resumed) or fail()s
// ---------------------------------------------------------------------------
static void handle_stall(std::vector<Pair*>& pairs, int NEED) {

  // phase 1: be patient (2.5 s on top of the 0.5 s already elapsed)
  auto t1 = clk::now();
  while(g_done.load(std::memory_order_acquire) < NEED && ms_since(t1) < 2500.0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  if(g_done.load(std::memory_order_acquire) >= NEED) return;

  // phase 2: require that absolutely nothing moves for another second
  std::vector<uint64_t> snap;
  snap.reserve(pairs.size());
  for(auto* p : pairs) snap.push_back(p->attempts.load(std::memory_order_relaxed));

  auto t2 = clk::now();
  while(g_done.load(std::memory_order_acquire) < NEED && ms_since(t2) < 1000.0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  if(g_done.load(std::memory_order_acquire) >= NEED) return;

  bool any_moved = false;
  for(size_t i = 0; i < pairs.size(); ++i) {
    if(pairs[i]->attempts.load(std::memory_order_relaxed) != snap[i]) any_moved = true;
  }

  // phase 3: does the state show a parked waiter whose predicate is set?
  bool suspect = false;
  for(auto* p : pairs) {
    if(p->w_in_wait.load(std::memory_order_relaxed) == 1 &&
       p->pred.load(std::memory_order_acquire) != 0 &&
       p->nf->num_waiters() != 0) {
      suspect = true;
    }
  }

  if(suspect && !any_moved) {
    // rescue: notify_all() uses a seq_cst fence, so it must release a waiter
    // that was left behind by a lost notify_one().
    for(auto* p : pairs) {
      if(p->w_in_wait.load(std::memory_order_relaxed) == 1) p->nf->notify_all();
    }
    auto t3 = clk::now();
    while(g_done.load(std::memory_order_acquire) < NEED && ms_since(t3) < 1500.0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if(g_done.load(std::memory_order_acquire) >= NEED) {
      fail("lost wakeup: waiter stayed blocked in commit_wait for >3.5s although "
           "the predicate was published before notify_one(); a rescue notify_all() "
           "released it immediately (notify_one's fence is not seq_cst)");
    }
    fail("lost wakeup: waiter permanently blocked in commit_wait with the "
         "predicate already set; even a rescue notify_all() did not release it");
  }

  // no clear signature: give it a lot more slack before calling it a hang
  auto t4 = clk::now();
  while(g_done.load(std::memory_order_acquire) < NEED && ms_since(t4) < 2000.0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  if(g_done.load(std::memory_order_acquire) >= NEED) return;

  fail("no progress for more than 6 seconds: a thread is stuck inside the "
       "notifier (lost wakeup / deadlock)");
}

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  int P = static_cast<int>(hw / 2);
  if(P < 1) P = 1;
  if(P > 8) P = 8;

  std::vector<Pair*> pairs;
  pairs.reserve(static_cast<size_t>(P));
  for(int i = 0; i < P; ++i) {
    Pair* p = new Pair();                 // leaked on purpose (see below)
    p->nf   = new tf::AtomicNotifier(1);  // never destroyed: exit(1) may leave
    pairs.push_back(p);                   // a parked waiter behind
  }

  std::fprintf(stderr, "pairs=%d threads=%d attempts/round=%d\n",
               P, 2*P, ATTEMPTS_PER_ROUND);

  std::vector<std::thread> th;
  th.reserve(static_cast<size_t>(2*P));
  for(int i = 0; i < P; ++i) {
    th.emplace_back(waiter_fn,   pairs[static_cast<size_t>(i)]);
    th.emplace_back(notifier_fn, pairs[static_cast<size_t>(i)]);
  }

  const int NEED = 2*P;
  auto t_begin = clk::now();
  uint64_t r = 0;

  while(true) {
    ++r;
    std::fprintf(stderr, "ROUND %llu\n", static_cast<unsigned long long>(r));

    g_done.store(0, std::memory_order_release);
    g_go.store(r, std::memory_order_release);

    auto t0 = clk::now();
    while(g_done.load(std::memory_order_acquire) < NEED) {
      if(ms_since(t0) > 500.0) {
        handle_stall(pairs, NEED);   // fail()s if truly stuck
        break;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    // make sure the round is really over before starting the next one
    while(g_done.load(std::memory_order_acquire) < NEED) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    if(ms_since(t_begin) > TIME_BUDGET_MS) break;
  }

  g_quit.store(1, std::memory_order_release);
  g_go.store(r + 1, std::memory_order_release);
  for(auto& t : th) t.join();

  uint64_t total_attempts = 0, total_blocked = 0;
  for(auto* p : pairs) {
    total_attempts += p->attempts.load(std::memory_order_relaxed);
    total_blocked  += p->blocked.load(std::memory_order_relaxed);
    if(p->nf->num_waiters() != 0) {
      fail("notifier waiter count is not balanced after all waits completed");
    }
  }

  std::fprintf(stderr,
    "no bug found: rounds=%llu attempts=%llu commit_wait-entries=%llu (sink=%llu)\n",
    static_cast<unsigned long long>(r),
    static_cast<unsigned long long>(total_attempts),
    static_cast<unsigned long long>(total_blocked),
    static_cast<unsigned long long>(g_sink.load(std::memory_order_relaxed)));

  return 0;
}

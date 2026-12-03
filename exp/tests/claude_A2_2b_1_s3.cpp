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
// Small utilities
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;
static clk::time_point g_t0;

static double elapsed_s() {
  return std::chrono::duration<double>(clk::now() - g_t0).count();
}

static inline void cpu_relax() {
#if defined(__i386__) || defined(__x86_64__)
  __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// bounded wait on a predicate; returns false on timeout (=> deadlock detected)
template <typename F>
static bool wait_cond(F f, double sec) {
  auto t0 = clk::now();
  long spins = 0;
  while(!f()) {
    if((++spins & 255) == 0) {
      if(std::chrono::duration<double>(clk::now() - t0).count() > sec) return false;
      if(spins > 8192) std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    cpu_relax();
  }
  return true;
}

// ---------------------------------------------------------------------------
// Shared test state
// ---------------------------------------------------------------------------

static int  g_N = 4;                       // number of worker (waiter) threads
static tf::AtomicNotifier* g_note = nullptr;

static std::atomic<unsigned long long> g_gen{0};   // round token
static std::atomic<int> g_mode{0};   // 0 = idle, 1 = plain wait, 2 = predicate protocol
static std::atomic<int> g_active{0}; // how many workers take part
static std::atomic<int> g_first{0};  // id of the first participating worker (rotates)
static std::atomic<int> g_ready{0};  // #workers that registered as waiters
static std::atomic<int> g_woke{0};   // #workers that came back from commit_wait
static std::atomic<int> g_ack{0};    // #workers that finished the round
static std::atomic<int> g_pred{0};   // user predicate for the Dekker protocol
static std::atomic<int> g_stop{0};
static std::atomic<int> g_done{0};

static bool participates(int id, int active, int first, int n) {
  int d = id - first;
  if(d < 0) d += n;
  return d < active;
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

static void worker_fn(int id) {
  unsigned long long local = 0;
  for(;;) {
    unsigned long long g;
    long spins = 0;
    for(;;) {
      g = g_gen.load(std::memory_order_acquire);
      if(g != local) break;
      if(g_stop.load(std::memory_order_relaxed)) return;
      ++spins;
      if(spins < 6000)       cpu_relax();
      else if(spins < 6200)  std::this_thread::yield();
      else                   std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    local = g;
    if(g_stop.load(std::memory_order_relaxed)) return;

    const int mode   = g_mode.load(std::memory_order_relaxed);
    const int active = g_active.load(std::memory_order_relaxed);
    const int first  = g_first.load(std::memory_order_relaxed);

    if(participates(id, active, first, g_N)) {
      if(mode == 1) {
        // become a *committed* waiter and block until notified
        g_note->prepare_wait((size_t)id);
        g_ready.fetch_add(1, std::memory_order_acq_rel);
        g_note->commit_wait((size_t)id);
        g_woke.fetch_add(1, std::memory_order_acq_rel);
      }
      else if(mode == 2) {
        // canonical notifier protocol with a user predicate
        g_ready.fetch_add(1, std::memory_order_acq_rel);
        if(g_pred.load(std::memory_order_seq_cst) == 0) {
          g_note->prepare_wait((size_t)id);
          if(g_pred.load(std::memory_order_seq_cst) != 0) {
            g_note->cancel_wait((size_t)id);
          }
          else {
            g_note->commit_wait((size_t)id);
          }
        }
        g_woke.fetch_add(1, std::memory_order_acq_rel);
      }
    }
    g_ack.fetch_add(1, std::memory_order_acq_rel);
  }
}

// ---------------------------------------------------------------------------
// Round driver helpers (main thread only)
// ---------------------------------------------------------------------------

static void step_begin(int mode, int active, int first) {
  g_ready.store(0, std::memory_order_relaxed);
  g_woke .store(0, std::memory_order_relaxed);
  g_ack  .store(0, std::memory_order_relaxed);
  g_mode .store(mode,   std::memory_order_relaxed);
  g_active.store(active,std::memory_order_relaxed);
  g_first.store(first,  std::memory_order_relaxed);
  g_gen.fetch_add(1, std::memory_order_acq_rel);
}

static void step_end() {
  if(!wait_cond([]{ return g_ack.load(std::memory_order_acquire) == g_N; }, 5.0)) {
    fail("timeout: workers never finished the round (thread stuck inside the notifier)");
  }
}

static void wait_committed(int active) {
  if(!wait_cond([active]{ return g_ready.load(std::memory_order_acquire) == active; }, 5.0)) {
    fail("timeout: workers never reached the committed-waiter state");
  }
}

// ---------------------------------------------------------------------------
// Phase 1: all workers commit, then notify_all() -- exact wake accounting
// ---------------------------------------------------------------------------

static void phase_notify_all(int iters, int rot) {
  for(int it = 0; it < iters; ++it) {
    step_begin(1, g_N, rot % g_N);
    wait_committed(g_N);
    // make sure everybody is really parked inside commit_wait
    std::this_thread::sleep_for(std::chrono::microseconds(200));
    if(g_woke.load(std::memory_order_acquire) != 0) {
      fail("a thread returned from commit_wait although nobody notified (spurious wakeup)");
    }
    g_note->notify_all();
    if(!wait_cond([]{ return g_woke.load(std::memory_order_acquire) == g_N; }, 5.0)) {
      fail("lost wakeup: notify_all() did not wake every committed waiter");
    }
    if(g_woke.load(std::memory_order_acquire) != g_N) {
      fail("wrong number of wakeups after notify_all()");
    }
    step_end();
    if(g_note->num_waiters() != 0) {
      fail("waiter count was not restored to zero after all waiters woke up");
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 2: K committed waiters + K notify_one() calls => all K must wake
// ---------------------------------------------------------------------------

static void phase_seq_notify_one(int iters, int rot) {
  for(int it = 0; it < iters; ++it) {
    step_begin(1, g_N, rot % g_N);
    wait_committed(g_N);
    std::this_thread::sleep_for(std::chrono::microseconds(200));
    if(g_woke.load(std::memory_order_acquire) != 0) {
      fail("a thread returned from commit_wait although nobody notified (spurious wakeup)");
    }
    for(int k = 0; k < g_N; ++k) {
      g_note->notify_one();
    }
    if(!wait_cond([]{ return g_woke.load(std::memory_order_acquire) == g_N; }, 5.0)) {
      fail("lost wakeup: N notify_one() calls failed to wake N committed waiters");
    }
    step_end();
    if(g_note->num_waiters() != 0) {
      fail("waiter count was not restored to zero after all waiters woke up");
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 3: notify_n()
// ---------------------------------------------------------------------------

static void phase_notify_n(int iters, int rot) {
  for(int it = 0; it < iters; ++it) {
    const int k = 1 + (it % (g_N - 1));            // 1 .. N-1
    step_begin(1, g_N, rot % g_N);
    wait_committed(g_N);
    std::this_thread::sleep_for(std::chrono::microseconds(200));
    if(g_woke.load(std::memory_order_acquire) != 0) {
      fail("a thread returned from commit_wait although nobody notified (spurious wakeup)");
    }
    g_note->notify_n((size_t)k);
    if(!wait_cond([]{ return g_woke.load(std::memory_order_acquire) >= 1; }, 5.0)) {
      fail("lost wakeup: notify_n(k>=1) woke no committed waiter at all");
    }
    g_note->notify_all();
    if(!wait_cond([]{ return g_woke.load(std::memory_order_acquire) == g_N; }, 5.0)) {
      fail("lost wakeup: waiters still blocked after notify_n() followed by notify_all()");
    }
    step_end();
    if(g_note->num_waiters() != 0) {
      fail("waiter count was not restored to zero after all waiters woke up");
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 4: exactly one committed, parked waiter + exactly one notify_one()
//          (highest sensitivity to a wake/epoch ordering bug)
// ---------------------------------------------------------------------------

static void phase_single_notify_one(int iters, int rot) {
  for(int it = 0; it < iters; ++it) {
    step_begin(1, 1, (rot + it) % g_N);
    wait_committed(1);
    // give the waiter time to finish spinning and actually park
    std::this_thread::sleep_for(std::chrono::microseconds(40));
    if(g_woke.load(std::memory_order_acquire) != 0) {
      fail("the single waiter returned from commit_wait before any notify (spurious wakeup)");
    }
    g_note->notify_one();
    if(!wait_cond([]{ return g_woke.load(std::memory_order_acquire) == 1; }, 5.0)) {
      fail("lost wakeup: notify_one() did not wake the single committed waiter");
    }
    if(g_woke.load(std::memory_order_acquire) != 1) {
      fail("wrong number of wakeups after a single notify_one()");
    }
    step_end();
  }
}

// ---------------------------------------------------------------------------
// Phase 5: full predicate protocol (Dekker race between waiter and notifier)
// ---------------------------------------------------------------------------

static void phase_predicate(int iters, unsigned& rng, int rot) {
  for(int it = 0; it < iters; ++it) {
    const int active = (it & 1) ? 1 : g_N;
    g_pred.store(0, std::memory_order_seq_cst);
    step_begin(2, active, (rot + it) % g_N);
    wait_committed(active);

    rng = rng * 1664525u + 1013904223u;
    unsigned d = (rng >> 13) % 400u;               // small random offset
    for(unsigned i = 0; i < d; ++i) cpu_relax();

    g_pred.store(1, std::memory_order_seq_cst);
    if(active == 1 && (it & 2)) g_note->notify_one();
    else                        g_note->notify_all();

    if(!wait_cond([active]{ return g_woke.load(std::memory_order_acquire) == active; }, 5.0)) {
      fail("lost wakeup: waiter stayed blocked although the predicate was set before notify");
    }
    if(g_woke.load(std::memory_order_acquire) != active) {
      fail("wrong number of threads completed the predicate protocol");
    }
    step_end();
  }
}

// ---------------------------------------------------------------------------

int main() {

  g_t0 = clk::now();

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  g_N = (int)hw;
  if(g_N < 2) g_N = 2;
  if(g_N > 8) g_N = 8;

  // local object: fail()/exit() must not run its (asserting) destructor
  tf::AtomicNotifier note((size_t)g_N);
  g_note = &note;

  std::thread watchdog([]{
    while(g_done.load(std::memory_order_relaxed) == 0) {
      if(elapsed_s() > 21.0) {
        fail("global timeout: the test stopped making progress (deadlock / lost wakeup)");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
  });

  std::vector<std::thread> workers;
  workers.reserve((size_t)g_N);
  for(int i = 0; i < g_N; ++i) workers.emplace_back(worker_fn, i);

  unsigned rng = 0x12345677u;
  const int MAX_ROUNDS = 400;
  const double BUDGET  = 13.0;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    phase_notify_all(2, round);
    phase_seq_notify_one(2, round);
    phase_notify_n(1, round);
    phase_predicate(250, rng, round);
    phase_single_notify_one(400, round);

    if(elapsed_s() > BUDGET) break;
  }

  // shutdown
  g_stop.store(1, std::memory_order_relaxed);
  g_gen.fetch_add(1, std::memory_order_acq_rel);
  for(auto& t : workers) t.join();

  g_done.store(1, std::memory_order_relaxed);
  watchdog.join();

  if(note.num_waiters() != 0) {
    fail("notifier still reports pending waiters after every thread has finished");
  }

  std::fprintf(stderr, "no bug found (%.2fs)\n", elapsed_s());
  return 0;
}

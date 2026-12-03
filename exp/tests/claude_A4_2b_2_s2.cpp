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
// Test below
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

clk::time_point g_t0;

long long ms_elapsed() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - g_t0).count();
}

// hard cap: never start a new cycle after this point
constexpr long long HARD_WORK_MS = 18500;

volatile unsigned g_sink = 0;
inline void spin_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    g_sink = g_sink + 1;
  }
}

// ---- shared state ---------------------------------------------------------

tf::AtomicNotifier*   g_nf = nullptr;
unsigned              g_nthreads = 0;

std::atomic<uint32_t> g_go{0};       // the user predicate (monotone round counter)
std::atomic<uint32_t> g_ack{0};      // per-cycle acknowledgements
std::atomic<uint32_t> g_stop{0};
std::atomic<uint32_t> g_exited{0};

// Exactly the documented wait protocol.
void waiter_body(size_t id) {
  uint32_t target = 1;
  bool done = false;

  while(!done) {
    for(;;) {
      if(g_go.load(std::memory_order_acquire) >= target) {
        break;                                     // predicate already true
      }
      if(g_stop.load(std::memory_order_acquire)) {
        done = true;
        break;
      }
      g_nf->prepare_wait(id);
      if(g_go.load(std::memory_order_acquire) >= target ||
         g_stop.load(std::memory_order_acquire)) {
        g_nf->cancel_wait(id);
        continue;                                  // re-evaluate at the top
      }
      g_nf->commit_wait(id);                       // may return spuriously
    }
    if(done) {
      break;
    }
    g_ack.fetch_add(1, std::memory_order_release);
    ++target;
  }

  g_exited.fetch_add(1, std::memory_order_release);
}

// Wait for every waiter to acknowledge the current publication.
void wait_for_acks(unsigned nthreads, int round, int cycle) {
  const auto start = clk::now();
  unsigned spins = 0;
  while(g_ack.load(std::memory_order_acquire) < nthreads) {
    if(++spins < 256) {
      continue;
    }
    spins = 0;
    std::this_thread::yield();
    if(clk::now() - start > std::chrono::milliseconds(4000)) {
      std::fprintf(stderr,
        "round %d cycle %d: only %u of %u waiters woke up (state waiters=%zu)\n",
        round, cycle, g_ack.load(std::memory_order_relaxed), nthreads,
        g_nf->num_waiters());
      fail("lost wakeup: waiter(s) blocked in commit_wait were never woken");
    }
  }
}

void run_phase(const char* name, unsigned nthreads, bool use_all,
               int cycles_per_round, long long phase_deadline_ms,
               int max_rounds, int& round) {

  g_nf = new tf::AtomicNotifier(nthreads);
  g_nthreads = nthreads;
  g_go.store(0, std::memory_order_relaxed);
  g_ack.store(0, std::memory_order_relaxed);
  g_stop.store(0, std::memory_order_relaxed);
  g_exited.store(0, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_seq_cst);

  std::fprintf(stderr, "# phase %s: %u waiter thread(s), %s\n",
               name, nthreads, use_all ? "notify_all/notify_n" : "notify_one");

  std::vector<std::thread> ts;
  ts.reserve(nthreads);
  for(unsigned i = 0; i < nthreads; ++i) {
    ts.emplace_back(waiter_body, static_cast<size_t>(i));
  }

  int rounds_done = 0;
  while(ms_elapsed() < phase_deadline_ms && rounds_done < max_rounds) {

    ++round;
    ++rounds_done;
    std::fprintf(stderr, "ROUND %d\n", round);

    for(int cycle = 0; cycle < cycles_per_round; ++cycle) {

      if(ms_elapsed() > HARD_WORK_MS) {
        break;
      }

      // No waiter can acknowledge until g_go moves, so this reset is safe.
      g_ack.store(0, std::memory_order_relaxed);

      // sweep the alignment of the notifier w.r.t. prepare_wait/commit_wait
      const unsigned d1 = static_cast<unsigned>((round * 7 + cycle * 13) & 63);
      const unsigned d2 = static_cast<unsigned>((round * 3 + cycle * 11) & 31);

      if((cycle & 15) == 0) {
        std::this_thread::yield();
      }
      else {
        spin_delay(d1);
      }

      // publish the predicate ...
      g_go.fetch_add(1, std::memory_order_release);

      // ... then land the notify right inside the waiter's race window
      spin_delay(d2);

      if(use_all) {
        if(cycle & 1) g_nf->notify_all();
        else          g_nf->notify_n(nthreads);
      }
      else {
        g_nf->notify_one();
      }

      // Invariant: at most one outstanding prepare_wait per waiter thread.
      const size_t nw = g_nf->num_waiters();
      if(nw > static_cast<size_t>(nthreads)) {
        std::fprintf(stderr,
          "round %d cycle %d: num_waiters()=%zu but only %u waiter threads exist\n",
          round, cycle, nw, nthreads);
        fail("waiter count corrupted (leaked/unbalanced waiter accounting in "
             "prepare_wait/commit_wait) -- notifications can be lost or spurious");
      }

      wait_for_acks(nthreads, round, cycle);
    }
  }

  // ---- shutdown: repeated notify_all must release everybody --------------
  g_stop.store(1, std::memory_order_release);
  const auto sd = clk::now();
  while(g_exited.load(std::memory_order_acquire) != nthreads) {
    g_nf->notify_all();
    if(clk::now() - sd > std::chrono::milliseconds(2500)) {
      std::fprintf(stderr, "shutdown: %u of %u waiters exited (state waiters=%zu)\n",
                   g_exited.load(std::memory_order_relaxed), nthreads,
                   g_nf->num_waiters());
      fail("lost wakeup: waiter(s) still blocked after repeated notify_all");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }

  for(auto& t : ts) {
    t.join();
  }

  // All waiters are gone: every prepare_wait must have been undone by
  // cancel_wait or commit_wait.
  const size_t left = g_nf->num_waiters();
  if(left != 0) {
    std::fprintf(stderr, "after joining all waiters: num_waiters()=%zu\n", left);
    fail("waiter count non-zero after every waiter finished "
         "(commit_wait does not release the waiter count)");
  }

  delete g_nf;
  g_nf = nullptr;
}

} // namespace

int main() {

  g_t0 = clk::now();
  int round = 0;

  // Phase 1: 2-thread ping-pong (main + one waiter), notify_one.
  // Maximum number of Dekker races per second; legal usage for one waiter.
  run_phase("A", 1u, /*use_all=*/false, /*cycles_per_round=*/3000,
            /*phase_deadline_ms=*/8000, /*max_rounds=*/1500, round);

  // Phase 2: heavy oversubscription + notify_all. Preemption inside the
  // prepare_wait -> predicate-check -> commit_wait window.
  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  const unsigned nt = std::max(4u, std::min(64u, hc * 2u));

  run_phase("B", nt, /*use_all=*/true, /*cycles_per_round=*/20,
            /*phase_deadline_ms=*/18000, /*max_rounds=*/1500, round);

  std::fprintf(stderr, "no bug found after %d rounds (%lld ms)\n",
               round, ms_elapsed());
  return 0;
}

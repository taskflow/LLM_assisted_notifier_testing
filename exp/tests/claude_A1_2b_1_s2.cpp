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
// Stress test for lost wakeups in tf::AtomicNotifier
// ---------------------------------------------------------------------------

#include <algorithm>

namespace {

using clk = std::chrono::steady_clock;

constexpr int INNER  = 512;    // racy iterations per round
constexpr int ROUNDS = 2000;   // hard bound; the time budget usually stops us first
constexpr int TMO_MS = 2500;   // per-wait deadlock timeout

int                  NW   = 4;        // number of worker threads
tf::AtomicNotifier*  g_nf = nullptr;  // leaked on purpose (see notes)

std::atomic<uint64_t> g_stage{0};      // monotonic release counter (main -> workers)
std::atomic<int>      g_committed{0};  // #threads that registered as waiters
std::atomic<int>      g_woken{0};      // #threads that returned from commit_wait
std::atomic<int>      g_bpred{0};      // predicate of the racy phase
std::atomic<int>      g_bdone{0};      // #threads that finished a racy iteration
std::atomic<int>      g_exited{0};     // #threads that left worker()
std::atomic<bool>     g_quit{false};

volatile unsigned g_sink = 0;

void spin_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) { g_sink = g_sink + 1u; }
}

// bounded wait for a counter to reach 'target'; false == timeout (deadlock)
bool wait_counter(std::atomic<int>& c, int target, int ms) {
  const auto deadline = clk::now() + std::chrono::milliseconds(ms);
  int spins = 0;
  while(c.load(std::memory_order_acquire) < target) {
    if(spins < 1000) { ++spins; std::this_thread::yield(); continue; }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
    if(clk::now() > deadline) {
      return c.load(std::memory_order_acquire) >= target;  // final chance
    }
  }
  return true;
}

// wait until main released stage 's'; false == test is shutting down
bool wait_stage(uint64_t s) {
  int spins = 0;
  for(;;) {
    if(g_stage.load(std::memory_order_acquire) >= s) return true;
    if(g_quit.load(std::memory_order_relaxed))       return false;
    if(spins < 2000) { ++spins; std::this_thread::yield(); }
    else             { std::this_thread::sleep_for(std::chrono::microseconds(100)); }
  }
}

// Become a committed waiter and stay there until somebody notifies.
// g_committed is bumped after prepare_wait(), i.e. after the waiter is
// *registered* in _state; commit_wait() can only ever return when the epoch
// changes, so a thread that got here can not leave without a notify.
void commit_phase(size_t id) {
  g_nf->prepare_wait(id);
  g_committed.fetch_add(1, std::memory_order_release);
  g_nf->commit_wait(id);
  g_woken.fetch_add(1, std::memory_order_release);
}

void worker(size_t id) {
  uint64_t s = 0;
  for(;;) {
    // ---------------- phase A: committed waiters + notify_all ----------------
    if(!wait_stage(++s)) break;
    commit_phase(id);

    // ---------------- phase B: documented racy wait protocol ----------------
    bool leaving = false;
    for(int k = 0; k < INNER; ++k) {
      if(!wait_stage(++s)) { leaving = true; break; }
      spin_delay((unsigned)((id * 17u + (unsigned)k * 29u) & 63u));
      while(g_bpred.load(std::memory_order_relaxed) == 0) {
        g_nf->prepare_wait(id);
        if(g_bpred.load(std::memory_order_relaxed) != 0) {
          g_nf->cancel_wait(id);
          break;
        }
        g_nf->commit_wait(id);
      }
      g_bdone.fetch_add(1, std::memory_order_release);
    }
    if(leaving) break;

    // ---------------- phase C: committed waiters + notify_n ------------------
    if(!wait_stage(++s)) break;
    commit_phase(id);
  }
  g_exited.fetch_add(1, std::memory_order_release);
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  NW = (int)std::min<unsigned>(8u, std::max<unsigned>(2u, hc));

  // Leaked on purpose: fail() calls exit(), which would otherwise run the
  // notifier destructor (and its assertion) while threads are still stuck.
  g_nf = new tf::AtomicNotifier(static_cast<size_t>(NW));

  std::vector<std::thread> ts;
  ts.reserve((size_t)NW);
  for(int i = 0; i < NW; ++i) {
    ts.emplace_back(worker, static_cast<size_t>(i));
  }

  const auto t0     = clk::now();
  const auto budget = std::chrono::seconds(12);
  bool       stop   = false;

  for(int r = 1; r <= ROUNDS && !stop; ++r) {

    if(clk::now() - t0 > budget) break;

    std::fprintf(stderr, "ROUND %d\n", r);

    // ===================== phase A: exact wakeup count =====================
    g_committed.store(0, std::memory_order_relaxed);
    g_woken.store(0, std::memory_order_relaxed);
    g_stage.fetch_add(1, std::memory_order_release);

    if(!wait_counter(g_committed, NW, TMO_MS)) {
      fail("timeout: not all threads reached the committed-waiter state (phase A)");
    }
    if(g_nf->num_waiters() != (size_t)NW) {
      fail("notifier reports a wrong waiter count while all threads are waiting (phase A)");
    }
    // give them time to actually block inside commit_wait
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if(g_woken.load(std::memory_order_acquire) != 0) {
      fail("commit_wait() returned although no notify was issued (phase A)");
    }

    g_nf->notify_all();

    if(!wait_counter(g_woken, NW, TMO_MS)) {
      fail("lost wakeup: notify_all() did not wake every committed waiter (phase A)");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if(g_woken.load(std::memory_order_acquire) != NW) {
      fail("wrong number of threads woke up after notify_all() (phase A)");
    }
    if(g_nf->num_waiters() != 0) {
      fail("waiter count is not zero after every waiter returned (phase A)");
    }

    // ============ phase B: prepare/re-check/commit against notify ==========
    for(int k = 0; k < INNER; ++k) {

      g_bpred.store(0, std::memory_order_relaxed);
      g_bdone.store(0, std::memory_order_relaxed);
      g_stage.fetch_add(1, std::memory_order_release);

      // vary the moment of the predicate store so that it lands before,
      // inside and after the waiters' prepare_wait / predicate re-check
      spin_delay((unsigned)((k * 61) & 255));

      g_bpred.store(1, std::memory_order_relaxed);
      g_nf->notify_all();

      if(!wait_counter(g_bdone, NW, TMO_MS)) {
        fail("lost wakeup: a thread is stuck in commit_wait() although the "
             "predicate was set and notify_all() was issued (racy phase)");
      }

      if((k & 63) == 63 && clk::now() - t0 > budget) { stop = true; break; }
    }
    if(stop) break;

    // ===================== phase C: notify_n semantics =====================
    const int kk = 1 + (r % (NW - 1));  // 1 .. NW-1

    g_committed.store(0, std::memory_order_relaxed);
    g_woken.store(0, std::memory_order_relaxed);
    g_stage.fetch_add(1, std::memory_order_release);

    if(!wait_counter(g_committed, NW, TMO_MS)) {
      fail("timeout: not all threads reached the committed-waiter state (phase C)");
    }
    if(g_nf->num_waiters() != (size_t)NW) {
      fail("notifier reports a wrong waiter count while all threads are waiting (phase C)");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if(g_woken.load(std::memory_order_acquire) != 0) {
      fail("commit_wait() returned although no notify was issued (phase C)");
    }

    g_nf->notify_n((size_t)kk);

    if(!wait_counter(g_woken, kk, TMO_MS)) {
      fail("lost wakeup: notify_n(k) woke fewer than k committed waiters (phase C)");
    }

    g_nf->notify_all();

    if(!wait_counter(g_woken, NW, TMO_MS)) {
      fail("lost wakeup: notify_all() failed to release the remaining waiters (phase C)");
    }
    if(g_woken.load(std::memory_order_acquire) != NW) {
      fail("wrong number of threads woke up in phase C");
    }
    if(g_nf->num_waiters() != 0) {
      fail("waiter count is not zero after every waiter returned (phase C)");
    }
  }

  // ============================== shutdown ==============================
  // Every worker is parked in wait_stage() at this point, so simply raising
  // the quit flag releases them; a thread that never shows up is stuck
  // somewhere inside the notifier.
  g_quit.store(true, std::memory_order_release);

  if(!wait_counter(g_exited, NW, 3000)) {
    fail("worker threads did not exit: a thread is blocked inside the notifier");
  }

  for(auto& t : ts) {
    t.join();
  }

  if(g_nf->num_waiters() != 0) {
    fail("notifier waiter count is not zero at the end of the test");
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

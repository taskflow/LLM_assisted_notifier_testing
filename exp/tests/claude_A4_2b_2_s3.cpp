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
// Stress test for tf::AtomicNotifier
//
//  * checks the waiter-accounting invariants of the eventcount protocol
//  * watchdogs a genuine lost wakeup (permanent stall with pending work)
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

// ---- tuning ---------------------------------------------------------------
constexpr int    MAX_ROUNDS  = 4000;  // hard cap on rounds
constexpr double TIME_BUDGET = 14.0;  // s, budget for the round loop
constexpr double STALL_LIMIT = 4.0;   // s of zero progress => lost wakeup
constexpr double DRAIN_LIMIT = 5.0;   // s to drain waiters at end of round

size_t              NW = 4;           // number of waiter slots / worker threads
tf::AtomicNotifier* EC = nullptr;      // intentionally never deleted

std::atomic<long>     g_tokens{0};     // the predicate: pending work items
std::atomic<long>     g_consumed{0};
std::atomic<int>      g_round_over{1};
std::atomic<unsigned> g_arrived{0};    // workers parked at end-of-round barrier
std::atomic<uint64_t> g_gen{0};        // round generation
std::atomic<int>      g_quit{0};
std::atomic<uint64_t> g_descend{0};    // bumped right before prepare_wait

inline void relax(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
  }
}

// Canonical usage of the notifier, exactly as documented.
void worker_main(size_t id) {

  uint64_t seen = 0;

  for(;;) {

    // wait for the next round (never touches the notifier here)
    while(g_gen.load(std::memory_order_acquire) == seen) {
      if(g_quit.load(std::memory_order_acquire)) return;
      std::this_thread::yield();
    }
    seen = g_gen.load(std::memory_order_acquire);

    while(!g_round_over.load(std::memory_order_acquire)) {

      // try to grab a work item
      long t = g_tokens.load(std::memory_order_acquire);
      bool got = false;
      while(t > 0) {
        if(g_tokens.compare_exchange_weak(t, t - 1,
             std::memory_order_acq_rel, std::memory_order_acquire)) {
          got = true;
          break;
        }
      }
      if(got) {
        g_consumed.fetch_add(1, std::memory_order_release);
        continue;
      }

      // nothing to do: go through prepare_wait / re-check / commit_wait
      g_descend.fetch_add(1, std::memory_order_release);
      EC->prepare_wait(id);
      if(g_tokens.load(std::memory_order_acquire) > 0 ||
         g_round_over.load(std::memory_order_acquire)) {
        EC->cancel_wait(id);
        continue;
      }
      EC->commit_wait(id);
    }

    // quiescent: this worker is provably outside the prepare/commit region
    g_arrived.fetch_add(1, std::memory_order_release);
  }
}

inline double secs_since(const clk::time_point& t) {
  return std::chrono::duration<double>(clk::now() - t).count();
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  unsigned n = hc;
  if(n < 3) n = 3;
  if(n > 8) n = 8;
  NW = n;

  // heap allocated and never freed: a fail() must not be masked/aborted by the
  // notifier's own destructor assertion.
  EC = new tf::AtomicNotifier(NW);

  std::vector<std::thread> ws;
  ws.reserve(NW);
  for(size_t i = 0; i < NW; ++i) {
    ws.emplace_back(worker_main, i);
  }

  const auto t_begin = clk::now();
  int round = 0;

  for(round = 1; round <= MAX_ROUNDS; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    if(secs_since(t_begin) > TIME_BUDGET) {
      break;
    }

    const bool     duel = ((round & 1) == 1);         // alternate flavours
    const unsigned k    = (unsigned)((round / 2) % 96) * 3u;  // swept in-window delay
    const long     TOK  = duel ? 48 : 192;

    g_consumed.store(0, std::memory_order_relaxed);
    g_tokens.store(0, std::memory_order_relaxed);
    g_arrived.store(0, std::memory_order_relaxed);
    g_round_over.store(0, std::memory_order_release);
    g_gen.fetch_add(1, std::memory_order_release);    // start the round

    // ---- producer phase: one token, one notify, timed into the race window --
    for(long i = 0; i < TOK; ++i) {

      if(duel) {
        // wait until some worker is *just about* to call prepare_wait, then
        // slide the notify across the prepare_wait/commit_wait window.
        const uint64_t d0 = g_descend.load(std::memory_order_acquire);
        for(int g = 0; g < 100000; ++g) {
          if(g_descend.load(std::memory_order_acquire) != d0) break;
          relax(1);
        }
        relax(k);
      }
      else if((i & 7) == 0) {
        relax(k & 31u);
      }

      g_tokens.fetch_add(1, std::memory_order_release);   // predicate = true
      if(!duel && (i & 15) == 0) {
        EC->notify_all();
      }
      else {
        EC->notify_one();
      }

      // invariant: at most NW outstanding prepare_wait's can be in flight
      if(EC->num_waiters() > NW) {
        fail("waiter count exceeded the number of waiter slots: a blocked waiter "
             "never released its slot (commit_wait does not decrement the waiter "
             "count) -- _state accounting is corrupted");
      }
    }

    // ---- consumption phase: NO extra notifications, so a missed wakeup stalls
    {
      auto last = clk::now();
      long prev = -1;
      for(;;) {
        long c = g_consumed.load(std::memory_order_acquire);
        if(c >= TOK) break;
        if(c != prev) { prev = c; last = clk::now(); }
        if(secs_since(last) > STALL_LIMIT) {
          fail("lost wakeup: work items are pending but every waiter stayed "
               "asleep (no progress for seconds after notify)");
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    }

    // ---- end of round: release everybody -----------------------------------
    g_round_over.store(1, std::memory_order_release);
    {
      auto t_drain = clk::now();
      while(g_arrived.load(std::memory_order_acquire) < NW) {
        EC->notify_all();
        if(secs_since(t_drain) > DRAIN_LIMIT) {
          fail("waiters failed to leave commit_wait even under repeated "
               "notify_all (lost wakeup)");
        }
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
    }

    // ---- quiescent point: every worker is outside prepare_wait/commit_wait --
    {
      const size_t left = EC->num_waiters();
      if(left != 0) {
        std::fprintf(stderr, "waiter count at quiescence = %zu (expected 0)\n", left);
        fail("leaked waiter count: prepare_wait was not matched by "
             "cancel_wait/commit_wait -- commit_wait never releases the waiter "
             "slot, so _state keeps a phantom waiter (destructor assertion "
             "would fire and notify_* can no longer tell that nobody waits)");
      }
    }
  }

  g_quit.store(1, std::memory_order_release);
  g_gen.fetch_add(1, std::memory_order_release);
  EC->notify_all();
  for(auto& t : ws) t.join();

  std::fprintf(stderr, "no bug found after %d rounds (%.2fs, %zu waiters)\n",
               round - 1, secs_since(t_begin), NW);
  return 0;
}

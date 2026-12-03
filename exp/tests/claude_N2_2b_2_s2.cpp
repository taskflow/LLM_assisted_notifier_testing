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
// Lost-wakeup stress test for tf::NonblockingNotifier
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

inline double ms_since(clk::time_point t) {
  return std::chrono::duration<double, std::milli>(clk::now() - t).count();
}

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline void spin_pause(unsigned n) {
  for(unsigned i = 0; i < n; ++i) cpu_relax();
}

inline uint64_t xs(uint64_t& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

struct Ctx {
  tf::NonblockingNotifier* nf {nullptr};
  int      notify_mode {0};   // 0: notify_one, 1: notify_n(1), 2: notify_all
  unsigned sweep {97};        // producer delay sweep modulus
  unsigned cjitter {7};       // consumer jitter mask (prepare_wait -> recheck)

  alignas(64) std::atomic<uint64_t> items    {0};  // the wait predicate
  alignas(64) std::atomic<uint64_t> consumed {0};
  alignas(64) std::atomic<uint64_t> produced {0};
  alignas(64) std::atomic<unsigned> prod_done{0};
  alignas(64) std::atomic<unsigned> exited   {0};
  alignas(64) std::atomic<int>      stop     {0};
};

inline bool try_take(Ctx& c) {
  uint64_t v = c.items.load(std::memory_order_acquire);
  while(v != 0) {
    if(c.items.compare_exchange_weak(v, v - 1,
                                     std::memory_order_acq_rel,
                                     std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

inline void do_notify(Ctx& c) {
  switch(c.notify_mode) {
    case 0:  c.nf->notify_one(); break;
    case 1:  c.nf->notify_n(1);  break;
    default: c.nf->notify_all(); break;
  }
}

// --------------------------------------------------------------------------
// producer: publish one item, notify, (optionally) hand off and wait for it
// to be consumed before publishing the next one.
// --------------------------------------------------------------------------
void producer_fn(Ctx* cp, uint64_t target, uint64_t seed, bool handoff) {
  Ctx& c = *cp;
  uint64_t r = seed | 1ull;

  for(uint64_t i = 0; i < target; ++i) {
    if(c.stop.load(std::memory_order_relaxed)) break;

    uint64_t rr = xs(r);
    // systematic sweep across the whole waiter protocol + small jitter
    unsigned d = static_cast<unsigned>(i % c.sweep) + static_cast<unsigned>(rr & 7u);
    // occasionally a long gap so that consumers definitely reach the parked
    // (committed, on-stack) state and the pop/_unpark path is exercised
    if(((rr >> 8) & 31u) == 0u) d += 1500u;
    spin_pause(d);

    // publish, then notify (update-then-check on the notifier side)
    c.items.fetch_add(1, std::memory_order_release);
    c.produced.fetch_add(1, std::memory_order_relaxed);
    do_notify(c);

    if(handoff) {
      unsigned spins = 0;
      while(c.items.load(std::memory_order_acquire) != 0) {
        if(c.stop.load(std::memory_order_relaxed)) break;
        if(++spins > 4000u) { std::this_thread::yield(); spins = 3000u; }
        else                { cpu_relax(); }
      }
    }
  }
  c.prod_done.fetch_add(1, std::memory_order_release);
}

// --------------------------------------------------------------------------
// consumer: canonical two-phase wait usage of the notifier
// --------------------------------------------------------------------------
void consumer_fn(Ctx* cp, size_t wid, uint64_t seed) {
  Ctx& c = *cp;
  uint64_t r = (seed * 0x9E3779B97F4A7C15ull) | 1ull;

  for(;;) {
    if(try_take(c)) {
      c.consumed.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    if(c.stop.load(std::memory_order_acquire)) break;

    c.nf->prepare_wait(wid);

    // legal user-side jitter: widens/shifts the recheck instant
    spin_pause(static_cast<unsigned>(xs(r) & c.cjitter));

    if(c.items.load(std::memory_order_acquire) != 0 ||
       c.stop.load(std::memory_order_acquire)) {
      c.nf->cancel_wait(wid);
      continue;
    }
    c.nf->commit_wait(wid);   // may park here
  }

  c.exited.fetch_add(1, std::memory_order_release);
}

// --------------------------------------------------------------------------
// one round
// --------------------------------------------------------------------------
void run_round(int round, unsigned hc) {

  unsigned nprod, ncons;
  bool     handoff;
  int      nmode;
  uint64_t target;

  auto clampu = [](unsigned v, unsigned lo, unsigned hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  };

  switch(round % 8) {
    case 0: nprod = 1; ncons = 1;                              handoff = true;  nmode = 0; target = 15000; break;
    case 1: nprod = 1; ncons = 2;                              handoff = true;  nmode = 0; target = 15000; break;
    case 2: nprod = 1; ncons = clampu(hc,     2, 4);           handoff = true;  nmode = 0; target = 12000; break;
    case 3: nprod = 1; ncons = clampu(hc > 1 ? hc - 1 : 2, 2, 6); handoff = false; nmode = 0; target = 20000; break;
    case 4: nprod = 1; ncons = 2;                              handoff = true;  nmode = 1; target = 15000; break;
    case 5: nprod = 2; ncons = clampu(hc > 2 ? hc - 2 : 2, 2, 4); handoff = false; nmode = 0; target = 8000;  break;
    case 6: nprod = clampu(hc / 2, 1, 8);
            ncons = clampu(hc / 2, 2, 8);                      handoff = false; nmode = 0; target = 5000;  break;
    default:nprod = 1; ncons = 3;                              handoff = true;  nmode = 2; target = 10000; break;
  }

  // local objects: std::exit() from fail() does not run their destructors,
  // so still-running threads can never touch destroyed state.
  tf::NonblockingNotifier notifier(ncons);

  Ctx c;
  c.nf          = &notifier;
  c.notify_mode = nmode;
  c.sweep       = 13u + static_cast<unsigned>((round * 7) % 211);
  c.cjitter     = (round % 2) ? 15u : 3u;

  std::vector<std::thread> threads;
  threads.reserve(nprod + ncons);
  for(unsigned i = 0; i < ncons; ++i) {
    threads.emplace_back(consumer_fn, &c, static_cast<size_t>(i),
                         static_cast<uint64_t>(round) * 1000u + i + 1u);
  }
  for(unsigned i = 0; i < nprod; ++i) {
    threads.emplace_back(producer_fn, &c, target,
                         static_cast<uint64_t>(round) * 77u + i + 3u, handoff);
  }

  const double STALL_MS          = 2000.0;
  const double ROUND_WATCHDOG_MS = 2500.0;

  auto     t_round = clk::now();
  auto     t_prog  = clk::now();
  uint64_t last    = 0;

  for(;;) {
    uint64_t cons = c.consumed.load(std::memory_order_relaxed);
    uint64_t itm  = c.items.load(std::memory_order_relaxed);
    unsigned pd   = c.prod_done.load(std::memory_order_acquire);

    if(pd == nprod && itm == 0) break;                 // round completed

    if(cons != last) {
      last   = cons;
      t_prog = clk::now();
    }
    else if(itm > 0 && ms_since(t_prog) > STALL_MS) {
      // suspected lost wakeup: confirm with an extra second of silence
      std::this_thread::sleep_for(std::chrono::milliseconds(1000));
      if(c.consumed.load(std::memory_order_relaxed) == cons &&
         c.items.load(std::memory_order_relaxed) > 0) {
        std::fprintf(stderr,
          "round %d: cfg(prod=%u cons=%u handoff=%d mode=%d) "
          "items=%llu produced=%llu consumed=%llu committed_waiters=%zu\n",
          round, nprod, ncons, (int)handoff, nmode,
          (unsigned long long)c.items.load(),
          (unsigned long long)c.produced.load(),
          (unsigned long long)c.consumed.load(),
          notifier.num_waiters());
        fail("lost wakeup: work items pending but no consumer made progress for 3s");
      }
      t_prog = clk::now();
    }

    if(ms_since(t_round) > ROUND_WATCHDOG_MS) break;   // slow, but progressing
    std::this_thread::sleep_for(std::chrono::microseconds(500));
  }

  // ---- shutdown: repeated notify_all() must free every parked consumer ----
  c.stop.store(1, std::memory_order_release);
  auto t_tear = clk::now();
  while(c.exited.load(std::memory_order_acquire) < ncons) {
    notifier.notify_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if(ms_since(t_tear) > 2000.0) {
      std::fprintf(stderr,
        "round %d: exited=%u/%u committed_waiters=%zu items=%llu\n",
        round, c.exited.load(), ncons, notifier.num_waiters(),
        (unsigned long long)c.items.load());
      fail("lost wakeup: consumers remain parked after repeated notify_all() at shutdown");
    }
  }

  for(auto& t : threads) t.join();

  if(notifier.num_waiters() != 0) {
    fail("waiter still registered as waiting after all threads exited");
  }
  if(c.consumed.load() > c.produced.load()) {
    fail("consumed more items than were produced");
  }
  // notifier destructor also asserts that no pre-waiter / stack entry leaked
}

} // namespace

int main() {

  const double TOTAL_BUDGET_MS = 14000.0;   // worst case ends well under 25s

  unsigned hc = std::thread::hardware_concurrency();
  if(hc < 2)  hc = 2;
  if(hc > 32) hc = 32;

  auto t_begin = clk::now();

  for(int round = 1; round <= 100000; ++round) {
    if(ms_since(t_begin) > TOTAL_BUDGET_MS) break;
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);
    run_round(round, hc);
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

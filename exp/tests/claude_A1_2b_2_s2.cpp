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
// Lost-wakeup stress test for tf::AtomicNotifier
// ---------------------------------------------------------------------------

#include <memory>
#include <cstdint>
#include <cstdio>

namespace {

using clk = std::chrono::steady_clock;

constexpr uint64_t ITERS_PER_ROUND = 2048;    // ~tens of ms per round
constexpr double   TIME_BUDGET_S   = 12.0;    // stop launching rounds after this
constexpr double   ABS_DEADLINE_S  = 21.0;    // hard stop (harness limit is 25s)
constexpr int      WD_TICK_MS      = 20;      // watchdog sampling period
constexpr int      WD_INWAIT_MS    = 2500;    // waiter parked in commit_wait after notify
constexpr int      WD_STALL_MS     = 8000;    // generic per-pair stall
constexpr int      MAIN_NOPROG_MS  = 8000;    // global no-progress backstop

std::atomic<uint64_t> g_token{0};   // main publishes round r by storing r+1
std::atomic<uint64_t> g_done{0};    // workers increment once per finished round
std::atomic<bool>     g_stop{false};
std::atomic<bool>     g_finished{false};

clk::time_point g_t0;

inline double secs_since(clk::time_point a) {
  return std::chrono::duration<double>(clk::now() - a).count();
}
inline long ms_since(clk::time_point a) {
  return (long)std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - a).count();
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

// very fine-grained delay (a few cycles per step) used to sweep the race window
inline uint32_t tiny_delay(uint32_t n, uint32_t x) {
  for(uint32_t i = 0; i < n; ++i) {
    x = x * 1664525u + 1013904223u;
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
  return x;
}

struct Pair {
  tf::AtomicNotifier notifier{1};                    // exactly one waiter slot
  alignas(128) std::atomic<uint64_t> flag{0};        // predicate: flag == it
  alignas(128) std::atomic<uint64_t> bar{0};         // 2-thread rendezvous
  alignas(128) std::atomic<uint64_t> witer{0};       // last iteration finished by waiter
  alignas(128) std::atomic<uint64_t> niter{0};       // last iteration finished by notifier
  alignas(128) std::atomic<int>      in_wait{0};     // waiter is inside commit_wait
  alignas(128) char pad{0};
};

// rendezvous of the two threads of one pair; target == 2*it
inline void barrier2(std::atomic<uint64_t>& bar, uint64_t target) {
  bar.fetch_add(1, std::memory_order_acq_rel);
  uint32_t spins = 0;
  while(bar.load(std::memory_order_acquire) < target) {
    if(++spins < 256) cpu_relax();
    else              std::this_thread::yield();
  }
}

inline bool wait_for_round(uint64_t r) {
  uint32_t spins = 0;
  while(g_token.load(std::memory_order_acquire) <= r) {
    if(++spins < 256) cpu_relax();
    else              std::this_thread::yield();
  }
  // g_stop is written before the token is published, so both threads of a pair
  // observe the same value and leave the loop together.
  return g_stop.load(std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// waiting side: canonical prepare_wait / check / commit_wait pattern
// ---------------------------------------------------------------------------
void waiter_fn(Pair* p) {
  for(uint64_t r = 0;; ++r) {
    if(wait_for_round(r)) return;
    for(uint64_t i = 0; i < ITERS_PER_ROUND; ++i) {
      const uint64_t it = r * ITERS_PER_ROUND + i + 1;
      barrier2(p->bar, 2 * it);

      // --- the race window starts here ---
      while(p->flag.load(std::memory_order_relaxed) != it) {
        p->notifier.prepare_wait(0);
        if(p->flag.load(std::memory_order_relaxed) == it) {
          p->notifier.cancel_wait(0);
          break;
        }
        p->in_wait.store(1, std::memory_order_relaxed);
        p->notifier.commit_wait(0);          // must not block forever
        p->in_wait.store(0, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
      }
      // --- end ---

      p->witer.store(it, std::memory_order_release);
    }
    g_done.fetch_add(1, std::memory_order_acq_rel);
  }
}

// ---------------------------------------------------------------------------
// notifying side: set predicate, then notify
// ---------------------------------------------------------------------------
void notifier_fn(Pair* p, uint32_t seed) {
  uint32_t rng = seed | 1u;
  for(uint64_t r = 0;; ++r) {
    if(wait_for_round(r)) return;
    for(uint64_t i = 0; i < ITERS_PER_ROUND; ++i) {
      const uint64_t it = r * ITERS_PER_ROUND + i + 1;
      barrier2(p->bar, 2 * it);

      // xorshift jitter: sweep the nanosecond-scale window after the barrier
      rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
      rng = tiny_delay(rng & 63u, rng);

      p->flag.store(it, std::memory_order_relaxed);   // predicate = true
      p->notifier.notify_one();                       // must not lose the waiter

      p->niter.store(it, std::memory_order_release);
    }
    g_done.fetch_add(1, std::memory_order_acq_rel);
  }
}

// ---------------------------------------------------------------------------
// watchdog: turns a permanent block into a reported failure
// ---------------------------------------------------------------------------
void watchdog_fn(std::vector<Pair*>* pairs) {
  const size_t P = pairs->size();
  std::vector<uint64_t> last(P, 0);
  std::vector<int> ms_inwait(P, 0), ms_stall(P, 0);
  char buf[256];

  while(!g_finished.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(WD_TICK_MS));
    for(size_t k = 0; k < P; ++k) {
      Pair* p = (*pairs)[k];
      const uint64_t w = p->witer.load(std::memory_order_acquire);
      const uint64_t n = p->niter.load(std::memory_order_acquire);
      const int      iw = p->in_wait.load(std::memory_order_relaxed);

      if(w != last[k] || n <= w) {           // progress, or notifier not ahead
        last[k] = w; ms_inwait[k] = 0; ms_stall[k] = 0;
        continue;
      }
      ms_stall[k] += WD_TICK_MS;
      ms_inwait[k] = iw ? (ms_inwait[k] + WD_TICK_MS) : 0;

      if(ms_inwait[k] >= WD_INWAIT_MS) {
        std::snprintf(buf, sizeof(buf),
          "lost wakeup: pair %zu waiter parked in commit_wait for %d ms although "
          "the predicate was set and notify_one() already returned "
          "(witer=%llu niter=%llu)",
          k, ms_inwait[k], (unsigned long long)w, (unsigned long long)n);
        fail(buf);
      }
      if(ms_stall[k] >= WD_STALL_MS) {
        std::snprintf(buf, sizeof(buf),
          "pair %zu made no progress for %d ms after notify (witer=%llu niter=%llu): "
          "wakeup appears lost",
          k, ms_stall[k], (unsigned long long)w, (unsigned long long)n);
        fail(buf);
      }
    }
  }
}

uint64_t total_progress(const std::vector<Pair*>& pairs) {
  uint64_t s = 0;
  for(Pair* p : pairs) {
    s += p->witer.load(std::memory_order_acquire);
    s += p->niter.load(std::memory_order_acquire);
  }
  return s;
}

} // namespace

int main() {
  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  size_t P = hw / 2;
  if(P < 2) P = 2;
  if(P > 8) P = 8;

  g_t0 = clk::now();

  std::vector<std::unique_ptr<Pair>> owned;
  std::vector<Pair*> pairs;
  owned.reserve(P);
  pairs.reserve(P);
  for(size_t i = 0; i < P; ++i) {
    owned.emplace_back(new Pair());
    pairs.push_back(owned.back().get());
  }

  std::vector<std::thread> ths;
  ths.reserve(2 * P);
  for(size_t i = 0; i < P; ++i) {
    ths.emplace_back(waiter_fn, pairs[i]);
    ths.emplace_back(notifier_fn, pairs[i], (uint32_t)(i * 2654435761u + 0x9e3779b9u));
  }
  std::thread wd(watchdog_fn, &pairs);

  uint64_t r = 0;
  for(;; ++r) {
    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)r);

    g_token.store(r + 1, std::memory_order_release);

    const uint64_t need = (uint64_t)(2 * P) * (r + 1);
    uint64_t        prog = total_progress(pairs);
    clk::time_point prog_t = clk::now();

    while(g_done.load(std::memory_order_acquire) < need) {
      std::this_thread::sleep_for(std::chrono::microseconds(300));
      const uint64_t now_prog = total_progress(pairs);
      if(now_prog != prog) { prog = now_prog; prog_t = clk::now(); }
      else if(ms_since(prog_t) > MAIN_NOPROG_MS) {
        fail("global stall: no waiter/notifier made any progress for 8 s while a "
             "round was outstanding (a waiter is blocked forever -> lost wakeup)");
      }
      if(secs_since(g_t0) > ABS_DEADLINE_S) {
        // still progressing, just slow: do not report a bug
        std::fprintf(stderr,
          "deadline reached while round %llu still running (progress ongoing)\n",
          (unsigned long long)r);
        std::exit(0);
      }
    }

    if(secs_since(g_t0) > TIME_BUDGET_S) break;
  }

  g_stop.store(true, std::memory_order_relaxed);
  g_token.store(r + 2, std::memory_order_release);

  for(auto& t : ths) t.join();
  g_finished.store(true, std::memory_order_release);
  wd.join();

  std::fprintf(stderr, "no bug found: %llu rounds x %llu iterations x %zu pairs in %.1f s\n",
               (unsigned long long)(r + 1), (unsigned long long)ITERS_PER_ROUND, P,
               secs_since(g_t0));
  return 0;
}

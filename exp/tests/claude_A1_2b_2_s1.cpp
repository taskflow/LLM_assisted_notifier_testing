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
// stress test for a lost wakeup in AtomicNotifier::prepare_wait
// ---------------------------------------------------------------------------

#include <cstdint>
#include <algorithm>

using clock_type = std::chrono::steady_clock;

static constexpr uint64_t ITERS_PER_ROUND = 5000;

// ---- low level helpers -----------------------------------------------------

static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// very fine grained delay (a couple of cycles per tick) used to sweep the
// relative offset between the waiter and the notifier
static inline void tiny_delay(unsigned n) noexcept {
  for(unsigned i = 0; i < n; ++i) {
#if defined(__GNUC__)
    __asm__ __volatile__("" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
  }
}

static inline uint64_t xrand(uint64_t& s) noexcept {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17;
  return s;
}

// ---- two-thread spin barrier ----------------------------------------------

struct Barrier2 {
  std::atomic<unsigned> count{0};
  std::atomic<unsigned> gen{0};

  void wait() noexcept {
    const unsigned g = gen.load(std::memory_order_acquire);
    if(count.fetch_add(1u, std::memory_order_acq_rel) == 1u) {
      count.store(0u, std::memory_order_relaxed);
      gen.store(g + 1u, std::memory_order_release);   // releases partner
      return;
    }
    unsigned spins = 0;
    while(gen.load(std::memory_order_acquire) == g) {
      if(++spins < 4000u) cpu_relax();
      else std::this_thread::yield();
    }
  }
};

// ---- one independent waiter/notifier pair ----------------------------------

struct alignas(256) Pair {
  tf::AtomicNotifier ec{size_t(1)};
  alignas(128) std::atomic<uint32_t> pred{0};      // the user predicate
  alignas(128) std::atomic<uint32_t> notified{0};  // notify_one() has returned
  alignas(128) std::atomic<uint32_t> phase{0};     // 1 == inside commit_wait
  alignas(128) std::atomic<uint64_t> progress{0};  // watchdog liveness counter
  alignas(128) std::atomic<uint32_t> quit{0};
  alignas(128) Barrier2 bar;
  alignas(128) uint64_t seed_w{1};
  uint64_t seed_n{2};
};

static std::atomic<bool>     g_stop{false};
static std::atomic<unsigned> g_finished{0};

// ---- waiter thread ---------------------------------------------------------

static void waiter_fn(Pair* p) {
  uint64_t rs = p->seed_w;

  for(uint64_t i = 0; ; ++i) {

    // reset round state (safe: notifier only touches these after the barrier)
    p->pred.store(0u, std::memory_order_relaxed);
    p->notified.store(0u, std::memory_order_relaxed);
    p->phase.store(0u, std::memory_order_relaxed);
    p->progress.fetch_add(1, std::memory_order_release);

    p->bar.wait();                                    // align with notifier
    if(p->quit.load(std::memory_order_relaxed)) break;

    // sweep the relative offset over the whole race window
    tiny_delay(static_cast<unsigned>(i & 255u) +
               static_cast<unsigned>(xrand(rs) & 7u));

    // ---- canonical notifier usage pattern ----
    if(p->pred.load(std::memory_order_relaxed) == 0u) {
      p->ec.prepare_wait(0);
      if(p->pred.load(std::memory_order_relaxed) == 0u) {
        p->phase.store(1u, std::memory_order_relaxed);
        p->ec.commit_wait(0);                         // <-- may be lost here
        p->phase.store(0u, std::memory_order_relaxed);
      }
      else {
        p->ec.cancel_wait(0);
      }
    }

    // once we are past the wait the predicate must become visible; give it a
    // very generous grace period so this can never be a spurious failure
    {
      unsigned s = 0;
      const auto dl = clock_type::now() + std::chrono::seconds(3);
      while(p->pred.load(std::memory_order_acquire) == 0u) {
        cpu_relax();
        if((++s & 1023u) == 0u && clock_type::now() > dl) {
          fail("waiter returned from the wait protocol but the predicate never "
               "became visible");
        }
      }
    }

    p->bar.wait();                                    // end of iteration
  }

  g_finished.fetch_add(1, std::memory_order_release);
}

// ---- notifier thread -------------------------------------------------------

static void notifier_fn(Pair* p) {
  uint64_t rs = p->seed_n;

  for(uint64_t i = 0; ; ++i) {

    // the notifier is the "leader": it decides when the pair stops, and the
    // decision becomes visible to the waiter through the barrier
    p->quit.store(g_stop.load(std::memory_order_relaxed) ? 1u : 0u,
                  std::memory_order_relaxed);

    p->bar.wait();
    if(p->quit.load(std::memory_order_relaxed)) break;

    tiny_delay(128u + static_cast<unsigned>(xrand(rs) & 7u));

    p->pred.store(1u, std::memory_order_relaxed);     // publish predicate
    p->ec.notify_one();                               // then notify
    p->notified.store(1u, std::memory_order_relaxed);

    p->bar.wait();
  }

  g_finished.fetch_add(1, std::memory_order_release);
}

// ---- diagnosis -------------------------------------------------------------

[[noreturn]] static void diagnose_stuck(Pair* p, size_t idx) {
  std::fprintf(stderr,
    "STALL on pair %zu: waiter is inside commit_wait, predicate=1, "
    "notify_one() already returned, notifier waiter-count=%zu\n",
    idx, p->ec.num_waiters());

  const uint64_t before = p->progress.load(std::memory_order_relaxed);
  for(int k = 0; k < 100; ++k) {                      // rescue attempt (<=0.5s)
    p->ec.notify_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    if(p->progress.load(std::memory_order_relaxed) != before) {
      fail("lost wakeup: waiter stayed blocked in commit_wait although the "
           "notifier had published the predicate and called notify_one(); only "
           "an extra external notify_all() released it");
    }
  }
  fail("lost wakeup: waiter permanently blocked in commit_wait after the "
       "predicate was published and notify_one() was called");
}

// ---- main ------------------------------------------------------------------

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  size_t P = hc / 2;
  if(P < 1)  P = 1;
  if(P > 16) P = 16;

  Pair* pairs = new Pair[P];                          // intentionally leaked
  for(size_t i = 0; i < P; ++i) {
    pairs[i].seed_w = 0x9E3779B97F4A7C15ull * (i + 1) + 0x12345u;
    pairs[i].seed_n = 0xD1B54A32D192ED03ull * (i + 7) + 0x6789Au;
  }

  std::fprintf(stderr,
    "pairs=%zu (threads=%zu), %llu handshakes per round\n",
    P, 2 * P, (unsigned long long)ITERS_PER_ROUND);

  uint64_t round = 1;
  std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)round);

  std::vector<std::thread> th;
  th.reserve(2 * P);
  for(size_t i = 0; i < P; ++i) {
    th.emplace_back(waiter_fn,   &pairs[i]);
    th.emplace_back(notifier_fn, &pairs[i]);
  }

  // ---- watchdog / round printer --------------------------------------------
  const auto t0       = clock_type::now();
  const auto deadline = t0 + std::chrono::milliseconds(16000);

  std::vector<uint64_t> last(P, 0);
  std::vector<int>      stall(P, 0);                  // in 20ms ticks

  while(clock_type::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    uint64_t minp = ~uint64_t(0);
    for(size_t i = 0; i < P; ++i) {
      Pair* p = &pairs[i];
      const uint64_t cur = p->progress.load(std::memory_order_acquire);
      if(cur != last[i]) { last[i] = cur; stall[i] = 0; }
      else if(++stall[i] >= 150) {                    // ~3s without progress
        if(p->pred.load(std::memory_order_relaxed)     == 1u &&
           p->notified.load(std::memory_order_relaxed) == 1u &&
           p->phase.load(std::memory_order_relaxed)    == 1u) {
          diagnose_stuck(p, i);                       // never returns
        }
        stall[i] = 100;                               // re-check in 1s
      }
      minp = std::min(minp, cur);
    }

    while(minp >= round * ITERS_PER_ROUND) {
      ++round;
      std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)round);
    }
  }

  // ---- shutdown -------------------------------------------------------------
  g_stop.store(true, std::memory_order_relaxed);

  // (1) no rescue: correct code always drains within milliseconds
  const auto sd = clock_type::now();
  while(g_finished.load(std::memory_order_acquire) < 2 * P &&
        clock_type::now() - sd < std::chrono::milliseconds(3000)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  if(g_finished.load(std::memory_order_acquire) < 2 * P) {
    // somebody is blocked; the only blocking point in this test is commit_wait
    size_t victim = P;
    for(size_t i = 0; i < P; ++i) {
      if(pairs[i].phase.load(std::memory_order_relaxed) == 1u &&
         pairs[i].pred.load(std::memory_order_relaxed)  == 1u) { victim = i; break; }
    }
    std::fprintf(stderr,
      "shutdown stalled: %u/%zu threads exited, blocked pair=%s\n",
      g_finished.load(std::memory_order_relaxed), 2 * P,
      victim == P ? "unknown" : "found");

    const auto r0 = clock_type::now();
    while(g_finished.load(std::memory_order_acquire) < 2 * P &&
          clock_type::now() - r0 < std::chrono::milliseconds(1500)) {
      for(size_t i = 0; i < P; ++i) pairs[i].ec.notify_all();  // rescue
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    fail("lost wakeup: waiter(s) still blocked in commit_wait after the "
         "predicate was published and notify_one() was called");
  }

  for(auto& t : th) t.join();

  std::fprintf(stderr,
    "no lost wakeup observed (%llu rounds, ~%llu handshakes per pair)\n",
    (unsigned long long)round,
    (unsigned long long)pairs[0].progress.load(std::memory_order_relaxed));

  return 0;
}

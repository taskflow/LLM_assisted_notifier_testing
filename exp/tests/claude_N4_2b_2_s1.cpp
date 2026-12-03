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

#include <cstdint>

using clk = std::chrono::steady_clock;

static constexpr uint64_t QUIT = ~uint64_t(0);

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static inline void spin_pause(unsigned n) {
  for (unsigned i = 0; i < n; ++i) cpu_relax();
}

struct alignas(64) PadU64 {
  std::atomic<uint64_t> v{0};
};

// --- shared state (heap allocated and deliberately leaked) -----------------

static tf::NonblockingNotifier* g_nfA  = nullptr;  // phase A: wake storm
static PadU64*                  g_flagA = nullptr; // per waiter predicate
static PadU64*                  g_acks  = nullptr; // cumulative acks (phase A)
static unsigned                 g_N     = 0;

static tf::NonblockingNotifier* g_nfB   = nullptr; // phase B: ping-pong
static PadU64*                  g_flagB = nullptr;
static PadU64*                  g_ackB  = nullptr;

static std::atomic<unsigned>*   g_exited = nullptr;

// --- waiters ---------------------------------------------------------------

static void waiterA(unsigned wid) {
  uint64_t t = 1;
  for (;;) {
    uint64_t v = g_flagA[wid].v.load(std::memory_order_seq_cst);
    while (v < t) {
      g_nfA->prepare_wait(wid);
      v = g_flagA[wid].v.load(std::memory_order_seq_cst);
      if (v >= t) {                      // predicate became true: back out
        g_nfA->cancel_wait(wid);
        break;
      }
      g_nfA->commit_wait(wid);           // park until notified
      v = g_flagA[wid].v.load(std::memory_order_seq_cst);
    }
    if (v == QUIT) break;
    g_acks->v.fetch_add(1, std::memory_order_seq_cst);
    ++t;                                 // immediately race back into prepare_wait
  }
  g_exited->fetch_add(1, std::memory_order_release);
}

static void waiterB() {
  uint64_t t = 1;
  for (;;) {
    uint64_t v = g_flagB->v.load(std::memory_order_seq_cst);
    while (v < t) {
      g_nfB->prepare_wait(0);
      v = g_flagB->v.load(std::memory_order_seq_cst);
      if (v >= t) {
        g_nfB->cancel_wait(0);
        break;
      }
      g_nfB->commit_wait(0);
      v = g_flagB->v.load(std::memory_order_seq_cst);
    }
    if (v == QUIT) break;
    g_ackB->v.store(t, std::memory_order_seq_cst);
    ++t;
  }
  g_exited->fetch_add(1, std::memory_order_release);
}

// --- bounded wait ----------------------------------------------------------

static void wait_until(std::atomic<uint64_t>& a, uint64_t want,
                       std::chrono::milliseconds limit, const char* msg) {
  const auto dl = clk::now() + limit;
  unsigned tries = 0;
  for (;;) {
    if (a.load(std::memory_order_seq_cst) >= want) return;
    if (++tries < 512) { spin_pause(32); continue; }
    if (clk::now() > dl) fail(msg);
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

// ---------------------------------------------------------------------------

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;
  unsigned N = hc < 4u ? 4u : (hc > 8u ? 8u : hc);
  g_N = N;

  g_nfA   = new tf::NonblockingNotifier(N);
  g_flagA = new PadU64[N];
  g_acks  = new PadU64();
  g_nfB   = new tf::NonblockingNotifier(1);
  g_flagB = new PadU64();
  g_ackB  = new PadU64();
  g_exited = new std::atomic<unsigned>(0);

  auto* threads = new std::vector<std::thread>();   // leaked on purpose
  threads->reserve(N + 1);
  for (unsigned i = 0; i < N; ++i) threads->emplace_back(waiterA, i);
  threads->emplace_back(waiterB);

  const auto t0 = clk::now();
  const auto work_budget = std::chrono::milliseconds(12000);
  const auto wait_limit  = std::chrono::milliseconds(4000);

  const int ITERS_A = 200;
  const int ITERS_B = 4000;

  uint64_t tA = 0, tB = 0;
  uint64_t rng = 0x9E3779B97F4A7C15ull;
  auto next = [&rng]() -> uint64_t {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
  };

  int round = 0;
  while (clk::now() - t0 < work_budget) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    // ---------------- phase A: N-waiter wake storm with notify_all ---------
    for (int it = 0; it < ITERS_A; ++it) {

      unsigned r = static_cast<unsigned>(next() & 0xFFu);

      // vary how much time the waiters get to pile up in prepare_wait /
      // commit_wait before the predicate is published
      if (r < 64u) {
        // no delay: publish while they are still racing into prepare_wait
      }
      else if (r < 192u) {
        spin_pause(r & 63u);
      }
      else {
        std::this_thread::yield();
        spin_pause(256);
      }

      ++tA;
      for (unsigned i = 0; i < N; ++i) {
        g_flagA[i].v.store(tA, std::memory_order_seq_cst);
      }

      // sometimes let the notification land right inside the pre-wait window
      spin_pause((r >> 3) & 7u);

      g_nfA->notify_all();

      wait_until(g_acks->v, tA * N, wait_limit,
                 "phase A: notify_all did not wake all waiters within 4s "
                 "(lost wakeup)");

      if (clk::now() - t0 > work_budget) break;
    }

    // ---------------- phase B: 1-waiter tight ping-pong with notify_one ----
    for (int it = 0; it < ITERS_B; ++it) {

      ++tB;
      g_flagB->v.store(tB, std::memory_order_seq_cst);
      if ((it & 3) == 1) cpu_relax();     // jitter the notify position slightly
      g_nfB->notify_one();

      wait_until(g_ackB->v, tB, wait_limit,
                 "phase B: notify_one did not wake the waiter within 4s "
                 "(lost wakeup)");

      if ((it & 511) == 511 && clk::now() - t0 > work_budget) break;
    }
  }

  // ---------------- shutdown --------------------------------------------
  for (unsigned i = 0; i < N; ++i) {
    g_flagA[i].v.store(QUIT, std::memory_order_seq_cst);
  }
  g_flagB->v.store(QUIT, std::memory_order_seq_cst);

  const auto sdl = clk::now() + std::chrono::seconds(4);
  while (g_exited->load(std::memory_order_acquire) < N + 1) {
    g_nfA->notify_all();
    g_nfB->notify_all();
    if (clk::now() > sdl) {
      fail("shutdown: a waiter never woke up after notify_all (lost wakeup)");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }

  for (auto& th : *threads) th.join();

  std::fprintf(stderr, "OK (%d rounds)\n", round);
  return 0;
}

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

using clk = std::chrono::steady_clock;
static clk::time_point g_t0;

static inline double secs() {
  return std::chrono::duration<double>(clk::now() - g_t0).count();
}

static inline void relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// very short, calibration-free busy delay (~2-3 cycles per unit)
static inline void spin(unsigned n) {
  volatile unsigned x = 0;
  for(unsigned i = 0; i < n; ++i) { x = x + i; }
  (void)x;
}

struct alignas(64) Slot {
  std::atomic<uint64_t> pred{0};
  std::atomic<uint64_t> ack{0};
  char pad[64 - 2 * sizeof(std::atomic<uint64_t>)];
};

static constexpr int MAX_B = 6;

static tf::AtomicNotifier* g_na = nullptr;   // phase A notifier: exactly 1 slot
static tf::AtomicNotifier* g_nb = nullptr;   // phase B notifier: W waiters + chaos

static Slot g_a_slot;
static Slot g_b_slot[MAX_B];

static std::atomic<int> g_quit{0};
static std::atomic<int> g_finished{0};
static std::atomic<int> g_chaos_active{0};
static std::atomic<int> g_chaos_quit{0};

// Canonical waiter loop from the AtomicNotifier documentation.
static void waiter_body(tf::AtomicNotifier* n, int slot, Slot* s) {
  uint64_t it = 1;
  for(;;) {
    while(s->pred.load(std::memory_order_acquire) < it) {
      n->prepare_wait((size_t)slot);
      if(s->pred.load(std::memory_order_acquire) >= it) {
        n->cancel_wait((size_t)slot);
        break;
      }
      n->commit_wait((size_t)slot);
    }
    if(g_quit.load(std::memory_order_relaxed)) {
      break;
    }
    s->ack.store(it, std::memory_order_release);
    ++it;
  }
  g_finished.fetch_add(1, std::memory_order_acq_rel);
}

// Waiter-count churn only: never notifies (a stray notify would repair and
// therefore hide a lost wakeup).
static void chaos_body(tf::AtomicNotifier* n, int slot) {
  uint64_t c = 0;
  while(!g_chaos_quit.load(std::memory_order_relaxed)) {
    if(!g_chaos_active.load(std::memory_order_relaxed)) {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      continue;
    }
    for(int b = 0; b < 64; ++b) {
      ++c;
      n->prepare_wait((size_t)slot);
      spin((unsigned)(c % 13));
      n->cancel_wait((size_t)slot);
      spin((unsigned)(c % 31));
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

// Three-stage detection. Stage 2 deliberately issues *no* notification, so a
// merely slow or descheduled thread recovers there instead of being reported.
static void wait_for_ack(tf::AtomicNotifier* n, Slot* s, uint64_t target,
                         const char* what) {

  for(int i = 0; i < 4000; ++i) {
    if(s->ack.load(std::memory_order_acquire) >= target) return;
    relax();
    if((i & 511) == 511) std::this_thread::yield();
  }

  auto t0 = clk::now();
  auto el0 = [&]{ return std::chrono::duration<double>(clk::now() - t0).count(); };
  while(el0() < 3.0) {
    if(s->ack.load(std::memory_order_acquire) >= target) return;   // just slow
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }

  std::fprintf(stderr,
    "SUSPECT: no progress for 3s [%s]: predicate=%llu wanted=%llu ack=%llu; "
    "probing with extra notifications\n", what,
    (unsigned long long)s->pred.load(std::memory_order_acquire),
    (unsigned long long)target,
    (unsigned long long)s->ack.load(std::memory_order_acquire));

  auto t1 = clk::now();
  auto el1 = [&]{ return std::chrono::duration<double>(clk::now() - t1).count(); };
  while(el1() < 1.5) {
    n->notify_all();
    n->notify_one();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if(s->ack.load(std::memory_order_acquire) >= target) {
      fail("lost wakeup: waiter stayed blocked in commit_wait although its "
           "predicate was already set and notify had been called; an extra "
           "notification released it");
    }
  }
  fail("no progress for >4.5s although the predicate was set and notify was "
       "called (lost wakeup / deadlock in AtomicNotifier)");
}

int main() {
  g_t0 = clk::now();

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  int W = (int)(hc / 2);
  if(W < 2)     W = 2;
  if(W > MAX_B) W = MAX_B;

  g_na = new tf::AtomicNotifier(1);              // leaked on purpose
  g_nb = new tf::AtomicNotifier((size_t)(W + 1));// leaked on purpose

  std::vector<std::thread> ts;
  ts.emplace_back(waiter_body, g_na, 0, &g_a_slot);
  for(int i = 0; i < W; ++i) {
    ts.emplace_back(waiter_body, g_nb, i, &g_b_slot[i]);
  }
  std::thread chaos(chaos_body, g_nb, W);

  const int A_ITERS = 3000;
  const int B_ITERS = 150;
  const double ROUND_BUDGET = 14.0;   // do not start a new round after this
  const double ITER_BUDGET  = 19.0;   // do not start a new iteration after this

  uint64_t a_it = 0, b_it = 0;
  uint64_t rng = 0x9E3779B97F4A7C15ull;
  int round = 0;

  while(secs() < ROUND_BUDGET) {
    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    // ---------------- phase A: 1 notifier, 1 waiter, timing sweep ---------
    for(int k = 0; k < A_ITERS; ++k) {
      if(secs() > ITER_BUDGET) break;
      rng = rng * 6364136223846793005ull + 1442695040888963407ull;

      unsigned m = (unsigned)k & 127u;
      unsigned d;
      if(m < 96)        d = m * 6u + (unsigned)((rng >> 40) % 7u); // fine sweep
      else if(m < 124)  d = 600u + (m - 96u) * 140u;               // coarse
      else              d = 20000u;                                // fully parked

      ++a_it;
      spin(d);
      g_a_slot.pred.store(a_it, std::memory_order_release);
      if(k & 1) g_na->notify_one();
      else      g_na->notify_all();
      wait_for_ack(g_na, &g_a_slot, a_it,
                   "single waiter: predicate set, then one notify");
    }

    // ---------------- phase B: W waiters, one notify_all, count churn -----
    g_chaos_active.store(round & 1, std::memory_order_release);
    for(int k = 0; k < B_ITERS; ++k) {
      if(secs() > ITER_BUDGET) break;
      rng = rng * 6364136223846793005ull + 1442695040888963407ull;
      ++b_it;
      spin((unsigned)((rng >> 33) % 500u));
      for(int i = 0; i < W; ++i) {
        g_b_slot[i].pred.store(b_it, std::memory_order_release);
      }
      g_nb->notify_all();
      for(int i = 0; i < W; ++i) {
        wait_for_ack(g_nb, &g_b_slot[i], b_it,
                     "multiple waiters: all predicates set, then one notify_all");
      }
    }
    g_chaos_active.store(0, std::memory_order_release);
  }

  // ---------------- clean shutdown --------------------------------------
  g_chaos_active.store(0, std::memory_order_release);
  g_chaos_quit.store(1, std::memory_order_release);
  g_quit.store(1, std::memory_order_relaxed);
  g_a_slot.pred.store(~uint64_t(0), std::memory_order_release);
  for(int i = 0; i < W; ++i) {
    g_b_slot[i].pred.store(~uint64_t(0), std::memory_order_release);
  }

  auto tsd = clk::now();
  while(g_finished.load(std::memory_order_acquire) < W + 1) {
    g_na->notify_all();
    g_nb->notify_all();
    g_na->notify_one();
    g_nb->notify_one();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if(std::chrono::duration<double>(clk::now() - tsd).count() > 3.0) {
      fail("waiters could not be released at shutdown even with repeated "
           "notifications while every predicate was satisfied (lost wakeup)");
    }
  }

  for(auto& t : ts) t.join();
  chaos.join();

  std::fprintf(stderr, "no bug found after %d rounds (%.1fs)\n", round, secs());
  return 0;
}

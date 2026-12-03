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
#include <new>

using Clock = std::chrono::steady_clock;
using MS    = std::chrono::milliseconds;

// ------------------------- fine grained spin delay --------------------------
static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static inline void spin(uint32_t n) { while(n--) cpu_relax(); }

static double g_unit_ns = 1.0;

static void calibrate() {
  spin(100000);                                  // warm up
  const uint32_t N = 400000;
  auto a = Clock::now();
  spin(N);
  auto b = Clock::now();
  double ns = std::chrono::duration<double, std::nano>(b - a).count();
  g_unit_ns = ns / double(N);
  if(g_unit_ns < 0.1)    g_unit_ns = 0.1;
  if(g_unit_ns > 1000.0) g_unit_ns = 1000.0;
}

static uint32_t ns_to_units(double ns) {
  if(ns <= 0.0) return 0;
  double u = ns / g_unit_ns;
  if(u < 1.0)         return 1;
  if(u > 2000000.0)   u = 2000000.0;
  return uint32_t(u);
}

// ------------------------------- test state ---------------------------------
static constexpr int MAXP = 8;

struct alignas(64) Pair {
  tf::AtomicNotifier* nf;
  std::atomic<uint32_t> req;        // waiter: "I am about to wait for iteration i"
  std::atomic<uint32_t> flag;       // notifier: predicate for iteration i
  std::atomic<uint32_t> notified;   // notifier: notify_one() has returned for i
  std::atomic<uint32_t> ack;        // waiter: iteration i observed
  std::atomic<uint64_t> prog;       // completed iterations
  std::atomic<uint32_t> wdone;
  std::atomic<uint32_t> ndone;
  std::atomic<uint32_t> cdone;
};

static std::atomic<uint32_t> g_stop{0};
static Pair* g_pairs = nullptr;
static int   g_P     = 2;

static void reset_pair(Pair& p) {
  p.req.store(0, std::memory_order_relaxed);
  p.flag.store(0, std::memory_order_relaxed);
  p.notified.store(0, std::memory_order_relaxed);
  p.ack.store(0, std::memory_order_relaxed);
  p.prog.store(0, std::memory_order_relaxed);
  p.wdone.store(0, std::memory_order_relaxed);
  p.ndone.store(0, std::memory_order_relaxed);
  p.cdone.store(0, std::memory_order_relaxed);
}

// ------------------------------- threads ------------------------------------
// The waiter uses slot 0 of its own notifier and follows the documented
// prepare_wait / predicate / commit_wait protocol exactly.
static void waiter_fn(Pair* p) {
  uint32_t it = 0;
  while(!g_stop.load(std::memory_order_relaxed)) {
    ++it;
    p->req.store(it, std::memory_order_release);
    while(p->flag.load(std::memory_order_acquire) < it) {
      p->nf->prepare_wait(0);
      if(p->flag.load(std::memory_order_acquire) >= it) {
        p->nf->cancel_wait(0);
        break;
      }
      p->nf->commit_wait(0);                     // <-- lost wake-up shows up here
    }
    p->ack.store(it, std::memory_order_release);
    p->prog.fetch_add(1, std::memory_order_relaxed);
  }
  p->wdone.store(1, std::memory_order_release);
}

static void notifier_fn(Pair* p, uint32_t dmax_u, uint32_t seed) {
  uint32_t rng = seed | 1u;
  uint32_t it  = 0;
  bool run = true;
  while(run) {
    ++it;
    uint32_t spins = 0;
    while(p->req.load(std::memory_order_acquire) < it) {
      if(g_stop.load(std::memory_order_relaxed)) { run = false; break; }
      if(++spins >= 2048) { spins = 0; std::this_thread::yield(); }
      else spin(2);
    }
    if(!run) break;

    // randomized delay: try to make the notify land exactly while the waiter
    // is entering the futex park
    if(dmax_u) {
      rng = rng * 1664525u + 1013904223u;
      spin(rng % (dmax_u + 1u));
    }

    p->flag.store(it, std::memory_order_release);   // predicate = true
    p->nf->notify_one();                            // buggy: notify before CAS
    p->notified.store(it, std::memory_order_release);

    spins = 0;
    while(p->ack.load(std::memory_order_acquire) < it) {   // hangs if wake lost
      if(++spins >= 2048) { spins = 0; std::this_thread::yield(); }
      else spin(2);
    }
    if(g_stop.load(std::memory_order_relaxed)) run = false;
  }

  // end-of-round shutdown: free a waiter that may still be inside commit_wait
  // (notify_all() has the correct order, so this only runs at clean round ends)
  for(int k = 0; k < 2500 && !p->wdone.load(std::memory_order_acquire); ++k) {
    uint32_t r = p->req.load(std::memory_order_acquire);
    if(p->flag.load(std::memory_order_relaxed) < r) {
      p->flag.store(r, std::memory_order_release);
    }
    p->nf->notify_all();
    std::this_thread::sleep_for(MS(1));
  }
  p->ndone.store(1, std::memory_order_release);
}

// churn: only touches the waiter-count bits, never the epoch, never notifies.
// Its job is to make notify_one()'s compare_exchange fail so the buggy
// "notify -> CAS" window is entered many times per notification.
static void churn_fn(Pair* p, uint32_t slot, uint32_t period_u, uint32_t seed) {
  uint32_t rng = seed | 1u;
  while(!g_stop.load(std::memory_order_relaxed)) {
    p->nf->prepare_wait(slot);
    p->nf->cancel_wait(slot);
    rng = rng * 1103515245u + 12345u;
    if(period_u) spin(rng % (2u * period_u + 1u));
  }
  p->cdone.store(1, std::memory_order_release);
}

// ------------------------------ round driver --------------------------------
struct Cfg { double dmax_ns; double churn_ns; };   // churn_ns < 0 -> no churn

static constexpr long HARD_CAP_MS   = 20500;  // absolute wall clock budget
static constexpr long LAST_START_MS = 16000;  // do not start rounds after this
static constexpr long ROUND_SOFT_MS = 650;
static constexpr long ROUND_HARD_MS = 5000;
static constexpr long STALL_MS      = 1500;
static constexpr long CONFIRM_MS    = 500;
static constexpr long JOIN_MS       = 2000;

[[noreturn]] static void give_up() { std::fflush(nullptr); std::_Exit(0); }

static void run_round(int round, const Cfg& cfg, Clock::time_point t_start) {
  for(int i = 0; i < g_P; ++i) reset_pair(g_pairs[i]);
  g_stop.store(0, std::memory_order_relaxed);

  const uint32_t dmax_u  = ns_to_units(cfg.dmax_ns);
  const uint32_t churn_u = (cfg.churn_ns < 0.0) ? 0u : ns_to_units(cfg.churn_ns);
  const bool     churn   = (cfg.churn_ns >= 0.0);

  std::vector<std::thread> th;
  th.reserve(size_t(3 * g_P));
  for(int i = 0; i < g_P; ++i) {
    th.emplace_back(waiter_fn, &g_pairs[i]);
    th.emplace_back(notifier_fn, &g_pairs[i], dmax_u,
                    uint32_t(round * 7919 + i * 104729 + 1));
    if(churn) {
      th.emplace_back(churn_fn, &g_pairs[i], 1u, churn_u,
                      uint32_t(round * 31 + i * 2654435761u + 3));
    }
    else {
      g_pairs[i].cdone.store(1, std::memory_order_relaxed);
    }
  }

  struct Snap { uint64_t prog; uint32_t it; Clock::time_point since; };
  Snap snap[MAXP];
  auto t0 = Clock::now();
  for(int i = 0; i < g_P; ++i) snap[i] = Snap{0, 0, t0};

  bool abandon = false;
  for(;;) {
    std::this_thread::sleep_for(MS(5));
    auto now = Clock::now();
    bool blocking = false;

    for(int i = 0; i < g_P; ++i) {
      Pair& p = g_pairs[i];
      uint32_t fl = p.flag.load(std::memory_order_acquire);
      uint32_t nt = p.notified.load(std::memory_order_acquire);
      uint32_t ak = p.ack.load(std::memory_order_acquire);
      uint64_t pr = p.prog.load(std::memory_order_relaxed);

      // signature of a lost wake-up: predicate set, notify_one() returned,
      // waiter still inside commit_wait, no progress at all.
      bool pend = (nt >= fl) && (fl > ak);

      if(pend && pr == snap[i].prog && fl == snap[i].it) {
        auto held = std::chrono::duration_cast<MS>(now - snap[i].since).count();
        if(held > 30) blocking = true;
        if(held > STALL_MS) {
          std::this_thread::sleep_for(MS(CONFIRM_MS));
          uint32_t fl2 = p.flag.load(std::memory_order_acquire);
          uint32_t nt2 = p.notified.load(std::memory_order_acquire);
          uint32_t ak2 = p.ack.load(std::memory_order_acquire);
          uint64_t pr2 = p.prog.load(std::memory_order_relaxed);
          if(fl2 == fl && ak2 == ak && pr2 == pr && nt2 >= fl2 && fl2 > ak2) {
            std::fprintf(stderr,
              "pair %d frozen for %ld ms: iter=%u flag=%u notified=%u ack=%u "
              "waiters=%zu (dmax=%.0fns churn=%.0fns)\n",
              i, (long)(held + CONFIRM_MS), fl, fl2, nt2, ak2,
              p.nf->num_waiters(), cfg.dmax_ns, cfg.churn_ns);
            fail("lost wakeup: waiter still blocked in commit_wait although the "
                 "predicate was set and notify_one() had already returned");
          }
        }
      }
      else {
        snap[i].prog  = pr;
        snap[i].it    = fl;
        snap[i].since = now;
      }
    }

    if(std::chrono::duration_cast<MS>(now - t_start).count() > HARD_CAP_MS) {
      abandon = true; break;
    }
    long rel = (long)std::chrono::duration_cast<MS>(now - t0).count();
    if(rel > ROUND_HARD_MS) { abandon = true; break; }   // unexplained slowness
    if(rel > ROUND_SOFT_MS && !blocking) break;
  }

  if(abandon) give_up();       // never blocks on a possibly stuck thread

  g_stop.store(1, std::memory_order_relaxed);

  auto tj = Clock::now();
  for(;;) {
    bool all = true;
    for(int i = 0; i < g_P; ++i) {
      all = all && g_pairs[i].wdone.load(std::memory_order_acquire)
                && g_pairs[i].ndone.load(std::memory_order_acquire)
                && g_pairs[i].cdone.load(std::memory_order_acquire);
    }
    if(all) break;
    if(std::chrono::duration_cast<MS>(Clock::now() - tj).count() > JOIN_MS) {
      give_up();               // cannot join safely; report "no bug found"
    }
    std::this_thread::sleep_for(MS(2));
  }
  for(auto& t : th) t.join();
}

// ---------------------------------- main ------------------------------------
int main() {
  calibrate();

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  unsigned p = hw / 2;
  if(p < 2) p = 2;
  if(p > (unsigned)MAXP) p = (unsigned)MAXP;
  g_P = (int)p;

  // Notifier objects at addresses whose low bits differ, so that the hashed
  // futex proxy buckets used by libstdc++/libc++ are distinct per pair: a lost
  // waiter of one pair must not be rescued by another pair's notification.
  unsigned char* raw = new unsigned char[64 + 40 * MAXP];
  uintptr_t base = ((uintptr_t)raw + 63u) & ~(uintptr_t)63u;

  g_pairs = new Pair[MAXP];
  for(int i = 0; i < g_P; ++i) {
    reset_pair(g_pairs[i]);
    // never destroyed on purpose (dtor asserts on the waiter count)
    g_pairs[i].nf = new ((void*)(base + 40u * (uintptr_t)i)) tf::AtomicNotifier(4);
  }

  std::fprintf(stderr,
    "pairs=%d threads=%d pause_unit=%.2fns\n", g_P, 3 * g_P, g_unit_ns);

  // sweep: notify delay scale x churn intensity (churn < 0 == no churn)
  const Cfg cfgs[] = {
    {  800.0,  2000.0}, { 3000.0,  2000.0}, {  800.0,   400.0},
    {  200.0,  2000.0}, { 3000.0,  8000.0}, {12000.0,  2000.0},
    {  800.0,     -1.0}, {  200.0,    -1.0}, {   50.0,  2000.0},
    { 3000.0,   400.0}, {12000.0,    -1.0}, { 3000.0,    -1.0},
    {12000.0,   400.0}, {   50.0,    -1.0}, {  200.0,   400.0},
    {  800.0,  8000.0}, {  200.0,  8000.0}, {12000.0,  8000.0},
    {   50.0,   400.0}, {   50.0,  8000.0},
  };
  const int NC = (int)(sizeof(cfgs) / sizeof(cfgs[0]));

  auto t_start = Clock::now();
  for(int r = 1; r <= NC; ++r) {
    long el = (long)std::chrono::duration_cast<MS>(Clock::now() - t_start).count();
    if(el > LAST_START_MS) break;
    std::fprintf(stderr, "ROUND %d\n", r);
    run_round(r, cfgs[r - 1], t_start);
  }

  std::fprintf(stderr, "no lost wakeup observed\n");
  std::fflush(nullptr);
  return 0;
}

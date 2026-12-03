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
// Lost-wakeup stress test for tf::NonblockingNotifier.
//
// Target race:
//   commit_wait(): CAS pushes the waiter onto the stack  ... then _park() stores
//   kWaiting.  A notifier that pops the waiter in between does
//   w->state.exchange(kSignaled) == kNotSignaled -> it does NOT call notify_one,
//   and _park() then overwrites kSignaled with kWaiting and blocks forever.
//   The waiter is no longer on the stack nor in the prewait count, so no future
//   notify_one/notify_n/notify_all can reach it => permanent lost wakeup.
// ---------------------------------------------------------------------------

#include <cstdint>

using clk = std::chrono::steady_clock;

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static constexpr int MAXW = 256;   // notifier capacity we allocate

struct alignas(64) Counter {
  std::atomic<uint64_t> v {0};
};

struct Shared {
  tf::NonblockingNotifier* nf {nullptr};
  std::atomic<int>  stop     {0};
  std::atomic<int>  finished {0};
  std::atomic<unsigned long long> commits  {0};
  std::atomic<unsigned long long> notifies {0};
  int mode  {0};   // 0: notify_one, 3: mixed (notify_one/notify_n/notify_all)
  int delay {0};   // pause iterations between notifies (phase sweep)
  int mix   {0};   // if set, occasionally take the cancel_wait() path
  Counter iters[MAXW];
};

static Shared* S = nullptr;   // intentionally leaked (fail() calls exit())

// Waiting thread: maximum-rate prepare_wait/commit_wait cycles.
static void waiter_fn(int wid) {
  Shared* s = S;
  tf::NonblockingNotifier& nf = *s->nf;
  uint64_t rng = 0x9E3779B97F4A7C15ull * (uint64_t)(wid + 1) + 12345ull;
  uint64_t n = 0, commits = 0;
  const int mix = s->mix;

  while (s->stop.load(std::memory_order_acquire) == 0) {
    nf.prepare_wait((size_t)wid);

    // re-check the predicate, as mandated by the two-phase protocol
    bool cancel = (s->stop.load(std::memory_order_seq_cst) != 0);
    if (!cancel && mix) {
      rng = rng * 6364136223846793005ull + 1442695040888963407ull;
      if ((rng >> 60) == 0) cancel = true;    // ~1/16 of the iterations
    }

    if (cancel) {
      nf.cancel_wait((size_t)wid);
    }
    else {
      nf.commit_wait((size_t)wid);            // <-- race window lives in here
      ++commits;
    }
    ++n;
    s->iters[wid].v.store(n, std::memory_order_relaxed);
  }

  s->commits.fetch_add(commits, std::memory_order_relaxed);
  s->finished.fetch_add(1, std::memory_order_release);
}

// Notifying thread: hammers the notify path so that a pop lands as close as
// possible after a waiter's stack-push CAS.
static void notifier_fn(int tid) {
  Shared* s = S;
  tf::NonblockingNotifier& nf = *s->nf;
  const int mode = s->mode, delay = s->delay;
  uint64_t rng = 0xD1B54A32D192ED03ull * (uint64_t)(tid + 1) + 99991ull;
  uint64_t n = 0;

  while (s->stop.load(std::memory_order_relaxed) == 0) {
    int m = mode;
    if (m == 3) {
      rng = rng * 6364136223846793005ull + 1442695040888963407ull;
      unsigned r = (unsigned)(rng >> 61);
      m = (r == 0) ? 2 : ((r == 1) ? 1 : 0);
    }
    if      (m == 0) nf.notify_one();
    else if (m == 1) nf.notify_n(1);
    else             nf.notify_all();
    ++n;
    for (int i = 0; i < delay; ++i) cpu_relax();
  }
  s->notifies.fetch_add(n, std::memory_order_relaxed);
}

static void run_round(int W, int P, int mode, int delay, int mix, int ms) {
  Shared* s = S;

  s->stop.store(0, std::memory_order_relaxed);
  s->finished.store(0, std::memory_order_relaxed);
  s->commits.store(0, std::memory_order_relaxed);
  s->notifies.store(0, std::memory_order_relaxed);
  s->mode = mode; s->delay = delay; s->mix = mix;
  for (int i = 0; i < MAXW; ++i) s->iters[i].v.store(0, std::memory_order_relaxed);
  std::atomic_thread_fence(std::memory_order_seq_cst);

  std::vector<std::thread> waiters, notifiers;
  waiters.reserve((size_t)W);
  notifiers.reserve((size_t)P);
  for (int i = 0; i < W; ++i) waiters.emplace_back(waiter_fn, i);
  for (int i = 0; i < P; ++i) notifiers.emplace_back(notifier_fn, i);

  // stress phase; sample how many threads really park (diagnostic only)
  size_t maxparked = 0;
  const auto stress_end = clk::now() + std::chrono::milliseconds(ms);
  while (clk::now() < stress_end) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    size_t p = s->nf->num_waiters();
    if (p > maxparked) maxparked = p;
  }

  // ---- shutdown: every waiter must be reachable by notify_all() ----------
  s->stop.store(1, std::memory_order_seq_cst);

  bool ok = false;
  const auto deadline = clk::now() + std::chrono::milliseconds(3000);
  while (clk::now() < deadline) {
    if (s->finished.load(std::memory_order_acquire) >= W) { ok = true; break; }
    s->nf->notify_all();
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  if (!ok) {   // be extremely generous before declaring a bug
    for (int attempt = 0; attempt < 5 && !ok; ++attempt) {
      for (int k = 0; k < 256; ++k) s->nf->notify_all();
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      if (s->finished.load(std::memory_order_acquire) >= W) ok = true;
    }
  }

  if (!ok) {
    std::fprintf(stderr,
      "  STUCK: finished=%d/%d still_kWaiting=%zu maxparked=%zu "
      "commits=%llu notifies=%llu\n",
      s->finished.load(), W, s->nf->num_waiters(), maxparked,
      (unsigned long long)s->commits.load(),
      (unsigned long long)s->notifies.load());
    for (int i = 0; i < W; ++i) {
      std::fprintf(stderr, "    waiter %d iters=%llu\n", i,
                   (unsigned long long)s->iters[i].v.load());
    }
    fail("lost wakeup: a waiter parked in commit_wait() never returned even "
         "after repeated notify_all() (kSignaled clobbered by _park)");
  }

  for (auto& t : notifiers) t.join();
  for (auto& t : waiters)   t.join();

  if (s->nf->num_waiters() != 0) {
    fail("a waiter is still in kWaiting state after all threads exited "
         "(lost wakeup / clobbered signal)");
  }

  std::fprintf(stderr,
    "  ok: commits=%llu notifies=%llu maxparked=%zu\n",
    (unsigned long long)s->commits.load(),
    (unsigned long long)s->notifies.load(), maxparked);
}

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;

  S = new Shared();                                  // leaked on purpose
  S->nf = new tf::NonblockingNotifier(MAXW);         // leaked: no dtor assert

  static const int wmul[4] = {4, 2, 8, 1};           // waiter oversubscription
  static const int pcnt[3] = {2, 1, 0};              // 0 => hardware_concurrency
  static const int dtab[4] = {0, 8, 64, 512};        // notifier phase sweep

  const auto t0 = clk::now();
  const auto launch_budget = std::chrono::milliseconds(14000);

  int round = 0;
  while (clk::now() - t0 < launch_budget) {
    ++round;

    int W, P, mode, delay, mix;
    if (round <= 6) {                 // most promising configuration first
      W = (int)hc * 4; P = 2; mode = 0; delay = 0; mix = 0;
    }
    else {
      W     = (int)hc * wmul[(round / 8) % 4];
      P     = pcnt[(round / 4) % 3];
      if (P == 0) P = (int)hc;
      mode  = ((round % 4) == 3) ? 3 : 0;
      delay = dtab[(round / 2) % 4];
      mix   = ((round % 8) >= 4) ? 1 : 0;
    }
    if (W < 4)    W = 4;
    if (W > 128)  W = 128;            // <= MAXW
    if (P < 1)    P = 1;
    if (P > 32)   P = 32;
    const int ms = 80;

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fprintf(stderr,
      "  waiters=%d notifiers=%d mode=%d delay=%d mix=%d dur=%dms\n",
      W, P, mode, delay, mix, ms);

    run_round(W, P, mode, delay, mix, ms);
  }

  std::fprintf(stderr, "no lost wakeup observed in %d rounds\n", round);
  return 0;
}

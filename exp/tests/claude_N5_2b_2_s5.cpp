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
// helpers
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static inline double ms_since(clk::time_point t) {
  return std::chrono::duration<double, std::milli>(clk::now() - t).count();
}

static inline void relax(unsigned n) {
#if defined(__x86_64__) || defined(__i386__)
  for (unsigned i = 0; i < n; ++i) __builtin_ia32_pause();
#else
  for (unsigned i = 0; i < n; ++i) std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

struct alignas(64) Slot {
  std::atomic<unsigned> v{0};
  char pad[64 - sizeof(std::atomic<unsigned>)]{};
};

struct alignas(64) Junk {
  std::atomic<uint64_t> v{0};
  char pad[64 - sizeof(std::atomic<uint64_t>)]{};
};

struct Ctx {
  tf::NonblockingNotifier* nf;
  int nthreads;
  int ntokens;
  int mode;                      // 0:notify_one 1:notify_n(1) 2:notify_n(2) 3:notify_all
  std::vector<Slot> slots;       // published tokens (the wait predicate)
  Junk junk[4];                  // contended lines used to load the store buffer
  std::atomic<uint64_t> passes{0};
  std::atomic<int> done{0};
  std::atomic<int> finished{0};

  Ctx(tf::NonblockingNotifier* n, int t, int k, int m)
    : nf(n), nthreads(t), ntokens(k), mode(m), slots(static_cast<size_t>(k)) {}
};

// is at least one token currently published?
static bool any_token(Ctx& c) {
  for (int i = 0; i < c.ntokens; ++i) {
    if (c.slots[i].v.load(std::memory_order_seq_cst) != 0) return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// worker: canonical two-phase wait usage of the notifier
// ---------------------------------------------------------------------------
static void worker(Ctx* cp, size_t wid) {
  Ctx& c = *cp;
  const int K = c.ntokens;
  uint64_t rng = 0x9e3779b97f4a7c15ull * (wid + 1) + 0x12345678u;
  auto nextr = [&]() -> uint64_t {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
  };
  const int start = static_cast<int>(wid % static_cast<size_t>(K));

  for (;;) {

    // ---- fast path: try to claim a published token -------------------------
    int idx = -1;
    for (int k = 0; k < K; ++k) {
      int i = start + k;
      if (i >= K) i -= K;
      if (c.slots[i].v.load(std::memory_order_relaxed) != 0 &&
          c.slots[i].v.exchange(0, std::memory_order_acquire) != 0) {
        idx = i;
        break;
      }
    }

    if (idx >= 0) {
      c.passes.fetch_add(1, std::memory_order_relaxed);
      if (c.done.load(std::memory_order_relaxed)) break;

      // random phase shift so notifications land at every possible point of
      // the other threads' prepare_wait / commit_wait sequence
      relax(static_cast<unsigned>(nextr() & 31u));

      // dirty a few contended cache lines; these stores sit in front of the
      // token store in the store buffer and keep the store->load window of
      // the notifying thread as wide as possible
      const uint64_t x = nextr();
      for (int s = 0; s < 4; ++s) c.junk[s].v.store(x, std::memory_order_relaxed);

      // publish the predicate with a PLAIN release store (an RMW would be a
      // full barrier on x86 and would hide a missing seq_cst fence), then
      // notify immediately with no delay in between.
      c.slots[idx].v.store(1, std::memory_order_release);

      switch (c.mode) {
        case 0:  c.nf->notify_one();  break;
        case 1:  c.nf->notify_n(1);   break;
        case 2:  c.nf->notify_n(2);   break;
        default: c.nf->notify_all();  break;
      }
      continue;
    }

    if (c.done.load(std::memory_order_seq_cst)) break;

    // ---- slow path: two-phase wait ----------------------------------------
    c.nf->prepare_wait(wid);

    bool any = false;
    for (int i = 0; i < K; ++i) {
      if (c.slots[i].v.load(std::memory_order_seq_cst) != 0) { any = true; break; }
    }
    if (any) { c.nf->cancel_wait(wid); continue; }

    if (c.done.load(std::memory_order_seq_cst)) { c.nf->cancel_wait(wid); break; }

    c.nf->commit_wait(wid);   // parks; a lost wakeup stalls forever here
  }

  c.finished.fetch_add(1, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// one round
// ---------------------------------------------------------------------------
static void run_round(int nthreads, int ntokens, int mode, int round_ms) {

  // deliberately leaked: never destroy a notifier that a buggy build might
  // have left with registered waiters (its destructor asserts on that).
  auto* nf = new tf::NonblockingNotifier(static_cast<size_t>(nthreads));

  Ctx c(nf, nthreads, ntokens, mode);
  for (int i = 0; i < ntokens; ++i) {
    c.slots[i].v.store(1, std::memory_order_relaxed);
  }

  std::vector<std::thread> th;
  th.reserve(static_cast<size_t>(nthreads));
  for (int i = 0; i < nthreads; ++i) {
    th.emplace_back(worker, &c, static_cast<size_t>(i));
  }

  // ---- monitor progress -------------------------------------------------
  uint64_t last = 0;
  auto tstart   = clk::now();
  auto lastprog = tstart;
  while (ms_since(tstart) < static_cast<double>(round_ms)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    uint64_t p = c.passes.load(std::memory_order_relaxed);
    if (p != last) { last = p; lastprog = clk::now(); }
  }

  // ---- stall verdict ----------------------------------------------------
  // A correct implementation guarantees: if a token is published, some thread
  // is running or is about to be woken. If nothing moved for a long time while
  // a token is available, a wakeup was lost.
  {
    uint64_t p = c.passes.load(std::memory_order_relaxed);
    if (p == last && ms_since(lastprog) > 250.0 && any_token(c)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1200));
      if (c.passes.load(std::memory_order_relaxed) == p && any_token(c)) {
        fail("lost wakeup: a token was published but every thread stayed "
             "parked and no progress happened for >1.4s");
      }
    }
  }

  // ---- shutdown (robust: repeated notify_all) ---------------------------
  c.done.store(1, std::memory_order_seq_cst);
  auto tsd = clk::now();
  while (c.finished.load(std::memory_order_acquire) < nthreads) {
    c.nf->notify_all();
    if (ms_since(tsd) > 2500.0) {
      // must not join a thread that may be parked forever
      fail("threads remained blocked in commit_wait despite repeated notify_all");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  for (auto& t : th) t.join();

  std::fprintf(stderr, "  threads=%d tokens=%d mode=%d passes=%llu\n",
               nthreads, ntokens, mode,
               static_cast<unsigned long long>(c.passes.load()));

  if (c.passes.load() == 0) {
    fail("no handoff happened at all in a round (notifications never delivered)");
  }
}

// ---------------------------------------------------------------------------
int main() {

  unsigned hwc = std::thread::hardware_concurrency();
  int H = static_cast<int>(hwc ? hwc : 4u);
  if (H < 2) H = 2;

  auto clampi = [](int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); };

  struct Cfg { int threads; int tokens; int mode; int ms; };
  const Cfg cfgs[] = {
    {2,     1,      0, 450},   // tightest ping-pong, notify_one
    {H,     1,      0, 450},
    {2 * H, 1,      0, 450},   // oversubscribed: preemption inside prewait
    {2 * H, H / 2,  0, 450},   // many concurrent notifiers/prewaiters
    {H,     2,      1, 450},   // notify_n(1)
    {2 * H, 3,      2, 450},   // notify_n(2) (pops from stack too)
    {H,     1,      3, 450},   // notify_all thundering herd
    {3 * H, 1,      0, 450},   // heavy oversubscription
    {4,     1,      0, 450},
    {2 * H, 1,      3, 450},
  };
  const int NCFG = static_cast<int>(sizeof(cfgs) / sizeof(cfgs[0]));

  const auto t0 = clk::now();
  const int ROUNDS = 26;

  for (int r = 1; r <= ROUNDS; ++r) {

    if (ms_since(t0) > 16000.0) break;   // keep the worst case well under 25s

    std::fprintf(stderr, "ROUND %d\n", r);

    const Cfg& cfg = cfgs[(r - 1) % NCFG];
    int threads = clampi(cfg.threads, 2, 64);
    int tokens  = clampi(cfg.tokens,  1, threads - 1);
    run_round(threads, tokens, cfg.mode, cfg.ms);
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

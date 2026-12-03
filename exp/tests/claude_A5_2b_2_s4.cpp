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
//  Stress test for the missing seq_cst fence in AtomicNotifier::notify_one().
// ---------------------------------------------------------------------------

#include <cstdint>
#include <algorithm>

using namespace std::chrono;

static constexpr uint32_t BIG = 0x20000000u;   // "everything is over" sentinel

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  asm volatile("yield" ::: "memory");
#else
  asm volatile("" ::: "memory");
#endif
}

// pure time delay, ~1-2 cycles per iteration, cannot be optimized away
static inline void busy(unsigned n) {
  for(unsigned i = 0; i < n; ++i) { asm volatile("" ::: "memory"); }
}

static inline void consume(uint32_t v) { asm volatile("" :: "r"(v)); }

// _state is the first member of AtomicNotifier (std::atomic<uint64_t>); read it
// so the watchdog can inspect the epoch.  Validated at startup by sanity_check().
static inline uint64_t raw_state(tf::AtomicNotifier* nf) {
  return reinterpret_cast<std::atomic<uint64_t>*>(reinterpret_cast<void*>(nf))
           ->load(std::memory_order_seq_cst);
}

static bool g_raw_ok = false;
static std::atomic<uint32_t> g_stop{0};

// heavily false-shared lines, used to back up the signaler's store buffer
struct alignas(64) NoiseLine { std::atomic<uint32_t> v[16]; };
static NoiseLine g_noise[4];

// all predicates share one cache line -> predicate store always needs an RFO
struct alignas(64) FlagLine { std::atomic<uint32_t> f[16]; };

struct alignas(64) Slot {
  std::atomic<uint32_t> ready{0};    char pad0[60];
  std::atomic<uint32_t> done{0};     char pad1[60];
  std::atomic<uint32_t> notified{0}; char pad2[60];
  std::atomic<uint64_t> cinfo{0};    char pad3[56];
  std::atomic<uint32_t> wexit{0};    char pad4[60];
};

struct alignas(128) NFH {
  tf::AtomicNotifier nf;
  char pad[128];
  NFH() : nf(1) {}
};

struct Pair {
  tf::AtomicNotifier* nf = nullptr;
  Slot* s = nullptr;
  std::atomic<uint32_t>* flag = nullptr;
  int id = 0;
};

// ---------------------------------------------------------------------------
// waiter: canonical notifier usage
// ---------------------------------------------------------------------------
static void waiter_fn(Pair pr, uint32_t seed) {
  tf::AtomicNotifier& nf = *pr.nf;
  Slot& s = *pr.s;
  std::atomic<uint32_t>& flag = *pr.flag;

  for(uint32_t k = 1; k < BIG - 32; ++k) {
    if(g_stop.load(std::memory_order_relaxed)) goto out;

    // epoch read BEFORE prepare_wait  =>  recorded epoch <= real waiter epoch
    // (conservative direction: can never produce a false positive)
    uint32_t ep0 = g_raw_ok ? uint32_t(raw_state(&nf) >> 32) : 0u;

    s.ready.store(k, std::memory_order_release);
    consume(flag.load(std::memory_order_relaxed));   // keep the line shared
    busy((unsigned)((k + seed) & 511u));             // sweep the race window

    while(flag.load(std::memory_order_acquire) < k) {
      if(g_stop.load(std::memory_order_relaxed)) goto out;
      nf.prepare_wait(0);
      if(flag.load(std::memory_order_acquire) >= k) {
        nf.cancel_wait(0);
        break;
      }
      // "I am about to park for round k, my epoch is >= ep0"
      s.cinfo.store((uint64_t(k) << 32) | uint64_t(ep0), std::memory_order_release);
      nf.commit_wait(0);
    }
    s.done.store(k, std::memory_order_release);
  }

out:
  s.ready.store(BIG, std::memory_order_release);
  s.done.store(BIG, std::memory_order_release);
  s.wexit.store(1, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// signaler: predicate = true; notify_one()
// ---------------------------------------------------------------------------
static void signaler_fn(Pair pr, uint32_t seed) {
  tf::AtomicNotifier& nf = *pr.nf;
  Slot& s = *pr.s;
  std::atomic<uint32_t>& flag = *pr.flag;

  for(uint32_t k = 1; k < BIG - 32; ++k) {
    for(;;) {
      uint32_t r = s.ready.load(std::memory_order_acquire);
      if(r >= BIG) goto out;
      if(r >= k) break;
      if(g_stop.load(std::memory_order_relaxed)) goto out;
      cpu_relax();
    }
    busy((unsigned)((((k + seed) >> 9) & 7u) * 8u));

    // fill the store buffer with pending, contended stores
    for(int i = 0; i < 4; ++i) {
      g_noise[i].v[pr.id].store(k, std::memory_order_relaxed);
    }

    flag.store(k, std::memory_order_release);   // predicate = true
    nf.notify_one();                            // <-- relaxed fence here
    s.notified.store(k, std::memory_order_release);

    for(;;) {
      if(s.done.load(std::memory_order_acquire) >= k) break;
      if(g_stop.load(std::memory_order_relaxed)) goto out;
      cpu_relax();
    }
    if(g_stop.load(std::memory_order_relaxed)) goto out;
  }

out:
  flag.store(BIG, std::memory_order_release);
  nf.notify_all();                              // correct fence: safe release
}

// ---------------------------------------------------------------------------
// watchdog snapshot
// ---------------------------------------------------------------------------
struct Snap {
  uint64_t ci = 0;
  uint32_t nk = 0, dn = 0, ep = 0, wc = 0;
  bool cand = false;    // sound (epoch based) deadlock candidate
  bool cand2 = false;   // conservative candidate (no epoch information)
};

static Snap snap_of(const Pair& pr) {
  Snap r;
  r.ci = pr.s->cinfo.load(std::memory_order_seq_cst);
  r.nk = pr.s->notified.load(std::memory_order_seq_cst);
  r.dn = pr.s->done.load(std::memory_order_seq_cst);
  if(g_raw_ok) {
    uint64_t st = raw_state(pr.nf);
    r.ep = uint32_t(st >> 32);
    r.wc = uint32_t(st & 0xffffffffu);
  }
  uint32_t ck = uint32_t(r.ci >> 32);
  uint32_t ce = uint32_t(r.ci & 0xffffffffu);
  bool base = (r.nk > 0) && (r.nk < BIG) && (ck == r.nk) && (r.dn < r.nk);
  r.cand2 = base;
  r.cand  = base && g_raw_ok && (r.ep == ce) && (r.wc >= 1);
  return r;
}

static bool same(const Snap& a, const Snap& b) {
  return a.ci == b.ci && a.nk == b.nk && a.dn == b.dn && a.ep == b.ep;
}

// ---------------------------------------------------------------------------
// validate the raw _state probe against the public API
// ---------------------------------------------------------------------------
static bool sanity_check() {
  tf::AtomicNotifier* n = new tf::AtomicNotifier(1);   // intentionally leaked
  bool ok = (raw_state(n) == 0) && (n->num_waiters() == 0);
  n->prepare_wait(0);
  ok = ok && ((raw_state(n) & 0xffffffffull) == 1) && (n->num_waiters() == 1);
  n->cancel_wait(0);
  ok = ok && (raw_state(n) == 0) && (n->num_waiters() == 0);
  n->prepare_wait(0);
  n->notify_all();                                   // must bump the epoch
  ok = ok && ((raw_state(n) >> 32) == 1);
  n->commit_wait(0);                                 // returns immediately
  ok = ok && (raw_state(n) == (uint64_t(1) << 32));
  return ok;
}

// ---------------------------------------------------------------------------
int main() {
  g_raw_ok = sanity_check();
  if(!g_raw_ok) {
    std::fprintf(stderr,
      "NOTE: raw _state probe unusable, falling back to conservative detection\n");
  }

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  const int P = (int)std::min(12u, std::max(2u, hw / 2));

  const auto t0     = steady_clock::now();
  const auto total  = milliseconds(17000);
  const auto rbudg  = g_raw_ok ? milliseconds(1500) : milliseconds(7000);

  std::fprintf(stderr, "pairs=%d (threads=%d)\n", P, 2 * P);

  for(int round = 1; round <= 64; ++round) {
    if(steady_clock::now() - t0 >= total) break;
    std::fprintf(stderr, "ROUND %d\n", round);

    FlagLine* fl  = new FlagLine();     // leaked on purpose (may still be in use
    Slot*     sl  = new Slot[P];        // by a stuck thread when we exit(1))
    NFH*      nfs = new NFH[P];
    for(int p = 0; p < P; ++p) fl->f[p].store(0, std::memory_order_relaxed);

    std::vector<Pair> prs(P);
    for(int p = 0; p < P; ++p) {
      prs[p].nf   = &nfs[p].nf;
      prs[p].s    = &sl[p];
      prs[p].flag = &fl->f[p];
      prs[p].id   = p;
    }

    g_stop.store(0, std::memory_order_seq_cst);

    std::vector<std::thread> ths;
    ths.reserve(2 * P);
    for(int p = 0; p < P; ++p) {
      ths.emplace_back(waiter_fn,   prs[p], (uint32_t)(round * 131u + p * 17u));
      ths.emplace_back(signaler_fn, prs[p], (uint32_t)(round * 977u + p * 29u));
    }

    // ---------------- watchdog ----------------
    std::vector<Snap> prev(P);
    std::vector<uint64_t> st_ci(P, 0);
    std::vector<uint32_t> st_nk(P, 0), st_dn(P, 0);
    std::vector<steady_clock::time_point> st_t(P, steady_clock::now());

    const auto deadline = steady_clock::now() + rbudg;
    int extra = 2;                       // extra polls after the deadline
    for(;;) {
      std::this_thread::sleep_for(milliseconds(200));
      auto now = steady_clock::now();
      for(int p = 0; p < P; ++p) {
        Snap cur = snap_of(prs[p]);

        if(cur.cand && prev[p].cand && same(cur, prev[p])) {
          std::fprintf(stderr,
            "pair %d: notified=%u waiter parked for round %u with epoch %u, "
            "current epoch %u, waiters=%u, done=%u\n",
            p, cur.nk, uint32_t(cur.ci >> 32), uint32_t(cur.ci & 0xffffffffu),
            cur.ep, cur.wc, cur.dn);
          fail("lost wakeup: predicate was set and notify_one() already returned, "
               "yet the waiter is parked in commit_wait() with an unchanged epoch "
               "and its notifier will never notify again (permanent deadlock)");
        }

        if(!g_raw_ok) {   // conservative fallback: long unexplained stall
          if(cur.cand2 && cur.ci == st_ci[p] && cur.nk == st_nk[p] &&
             cur.dn == st_dn[p]) {
            if(now - st_t[p] > seconds(5)) {
              fail("lost wakeup: predicate set and notify_one() returned, but the "
                   "waiter made no progress for 5 seconds");
            }
          }
          else {
            st_ci[p] = cur.ci; st_nk[p] = cur.nk; st_dn[p] = cur.dn; st_t[p] = now;
          }
        }

        prev[p] = cur;
      }
      if(now >= deadline && --extra <= 0) break;
    }

    // ---------------- shutdown ----------------
    g_stop.store(1, std::memory_order_seq_cst);
    bool all = false;
    auto sd = steady_clock::now();
    while(steady_clock::now() - sd < seconds(3)) {
      all = true;
      for(int p = 0; p < P; ++p) {
        if(!sl[p].wexit.load(std::memory_order_acquire)) {
          all = false;
          fl->f[p].store(BIG, std::memory_order_release);
          prs[p].nf->notify_all();      // correct fence -> must release the waiter
        }
      }
      if(all) break;
      std::this_thread::sleep_for(milliseconds(2));
    }
    if(!all) {
      fail("waiter thread never returned from commit_wait() even after repeated "
           "notify_all() rescue attempts (stuck in the notifier)");
    }

    for(auto& t : ths) t.join();
  }

  std::fprintf(stderr, "no lost wakeup observed\n");
  return 0;
}

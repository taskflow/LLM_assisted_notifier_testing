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
// Focused store-buffer (SB) litmus test for tf::NonblockingNotifier
//
// waiter   : prepare_wait()  [RMW on _state, must be followed by a seq_cst
//                             fence]           ; r = X.load(relaxed)
// notifier : X.store(1, relaxed)               ; notify_one() [seq_cst fence
//                                                 then load of _state]
//
// With both seq_cst fences present the outcome "waiter reads X==0 AND the
// notifier sees no waiter" is forbidden, hence the waiter can never be parked
// once notify_one() has returned.  If the fence in prepare_wait() is weakened,
// that outcome becomes possible and the single waiter is lost forever.
// ---------------------------------------------------------------------------

#include <cstdint>

namespace {

using Clock = std::chrono::steady_clock;

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  __asm__ __volatile__("" ::: "memory");
#endif
}

inline uint64_t xs(uint64_t& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

constexpr uint64_t STOP_TICKET = ~uint64_t(0);
constexpr int      NSCRATCH    = 8;

struct alignas(128) Line {
  std::atomic<uint64_t> v{0};
  char pad[128 - sizeof(std::atomic<uint64_t>)];
};

struct Pair {
  Pair() : nf(1) {}

  alignas(128) tf::NonblockingNotifier nf;      // holds _state (own line)
  alignas(128) std::atomic<int>      X{0};      // the user predicate (own line)
  alignas(128) std::atomic<uint64_t> go{0};     // notifier -> waiter ticket
  alignas(128) std::atomic<uint64_t> done{0};   // waiter -> notifier ack

  alignas(128) std::atomic<unsigned> jA{0};     // config (read-mostly)
  std::atomic<unsigned> jB{0};
  std::atomic<unsigned> scratch_on{0};

  alignas(128) std::atomic<uint64_t> iters{0};  // bookkeeping (written by B)
  std::atomic<int> bug{0};                      // 1 = lost wakeup, 2 = abandoned
  std::atomic<int> waiter_exited{0};
  std::atomic<int> notifier_exited{0};

  alignas(128) Line scratch[NSCRATCH];          // store-buffer padding
};

std::atomic<bool> g_stop{false};
std::atomic<int>  g_bug{0};

// ---------------------------------------------------------------------------
// the waiter: exactly one prepare_wait() per ticket
// ---------------------------------------------------------------------------
void waiter_fn(Pair* p, uint64_t seed) {

  uint64_t rng  = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
  uint64_t last = 0;

  for (;;) {

    uint64_t g;
    unsigned spins = 0;
    for (;;) {
      g = p->go.load(std::memory_order_acquire);
      if (g != last) break;
      if (++spins >= (1u << 16)) { spins = 0; std::this_thread::yield(); }
      else                       { cpu_relax(); }
    }
    if (g == STOP_TICKET) break;
    last = g;

    // sub-100ns randomized arrival offset
    unsigned ja = p->jA.load(std::memory_order_relaxed);
    if (ja) {
      unsigned d = (unsigned)(xs(rng) % (uint64_t)(ja + 1u));
      for (unsigned k = 0; k < d; ++k) cpu_relax();
    }

    // amplification: dirty a handful of remotely-owned lines so that the
    // store part of the RMW inside prepare_wait() lingers in the store buffer
    if (p->scratch_on.load(std::memory_order_relaxed)) {
      for (int i = 0; i < NSCRATCH; ++i) {
        p->scratch[i].v.store(g, std::memory_order_relaxed);
      }
    }

    // ----------------- the critical sequence (waiter side) -----------------
    p->nf.prepare_wait(0);
    if (p->X.load(std::memory_order_relaxed) != 0) {   // relaxed on purpose:
      p->nf.cancel_wait(0);                            // prepare_wait() must
    }                                                  // carry the seq_cst
    else {                                             // fence
      p->nf.commit_wait(0);
    }
    // -----------------------------------------------------------------------

    p->done.store(g, std::memory_order_release);
  }

  p->waiter_exited.store(1, std::memory_order_release);
}

// Returns true if the round completed normally, false if this pair must stop.
bool finish_round(Pair* p, uint64_t t) {

  // (a) fast spin: covers the normal case incl. a futex round trip
  for (int k = 0; k < 20000; ++k) {
    if (p->done.load(std::memory_order_acquire) == t) return true;
    cpu_relax();
  }

  // (b) the waiter is late. If it is PARKED, this is a proof of a lost wakeup:
  //     notify_one() has already returned and no further notification exists.
  bool parked = false;
  auto t0 = Clock::now();
  while (p->done.load(std::memory_order_acquire) != t) {
    if (p->nf.num_waiters() > 0) { parked = true; break; }
    if (Clock::now() - t0 > std::chrono::seconds(2)) break;
    std::this_thread::yield();
  }
  if (!parked && p->done.load(std::memory_order_acquire) == t) return true;

  // (c) rescue, so that the process can shut down (and to confirm the park)
  bool revived = false;
  for (int k = 0; k < 2000; ++k) {
    if (p->done.load(std::memory_order_acquire) == t) { revived = true; break; }
    p->nf.notify_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  if (parked) {
    std::fprintf(stderr,
      "pair stalled: waiter was parked (num_waiters>0) although the predicate "
      "was published before notify_one(); rescue notify_all() revived=%d\n",
      (int)revived);
    p->bug.store(1, std::memory_order_relaxed);
    g_bug.store(1, std::memory_order_release);
    g_stop.store(true, std::memory_order_release);
  }
  else {
    // no parked waiter -> just a very slow / preempted thread; never reported
    // as a bug, this pair is simply abandoned.
    p->bug.store(2, std::memory_order_relaxed);
  }

  p->go.store(STOP_TICKET, std::memory_order_release);
  p->notifier_exited.store(1, std::memory_order_release);
  return false;
}

// ---------------------------------------------------------------------------
// the notifier: publishes the predicate and notifies exactly once per ticket
// ---------------------------------------------------------------------------
void notifier_fn(Pair* p, uint64_t seed) {

  uint64_t rng = seed * 0xD1B54A32D192ED03ull + 0x9E3779B9ull;
  uint64_t t = 0, n = 0;

  while (!g_stop.load(std::memory_order_relaxed)) {

    ++t;

    if (p->scratch_on.load(std::memory_order_relaxed)) {
      for (int i = 0; i < NSCRATCH; ++i) {           // own the scratch lines
        p->scratch[i].v.store(t, std::memory_order_relaxed);
      }
    }

    p->X.store(0, std::memory_order_relaxed);        // reset the predicate
    p->go.store(t, std::memory_order_release);       // release the waiter

    unsigned jb = p->jB.load(std::memory_order_relaxed);
    if (jb) {
      unsigned d = (unsigned)(xs(rng) % (uint64_t)(jb + 1u));
      for (unsigned k = 0; k < d; ++k) cpu_relax();
    }

    // ---------------- the critical sequence (notifier side) ----------------
    p->X.store(1, std::memory_order_relaxed);
    p->nf.notify_one();                 // starts with a seq_cst fence
    // -----------------------------------------------------------------------

    if (p->done.load(std::memory_order_acquire) != t) {
      if (!finish_round(p, t)) return;
    }
    p->iters.store(++n, std::memory_order_relaxed);
  }

  p->go.store(STOP_TICKET, std::memory_order_release);
  p->notifier_exited.store(1, std::memory_order_release);
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;
  int G = (int)(hc / 2);
  if (G < 1) G = 1;
  if (G > 8) G = 8;

  std::vector<Pair*> ps;
  ps.reserve((size_t)G);
  for (int i = 0; i < G; ++i) ps.push_back(new Pair());   // leaked on purpose

  std::vector<std::thread> th;
  th.reserve((size_t)(2 * G));
  for (int i = 0; i < G; ++i) th.emplace_back(waiter_fn,   ps[i], (uint64_t)(2*i+1));
  for (int i = 0; i < G; ++i) th.emplace_back(notifier_fn, ps[i], (uint64_t)(2*i+2));

  // offsets are swept in *pause* units (~1-40 ns each) and additionally
  // randomized per iteration, so the whole race window is covered densely.
  static const unsigned jBtab[] = {0,1,2,3,4,5,6,8,10,12,14,16,20,24,32,40,48,64,96,160};
  static const unsigned jAtab[] = {0,1,2,4,8};
  const int NB = (int)(sizeof(jBtab)/sizeof(jBtab[0]));
  const int NA = (int)(sizeof(jAtab)/sizeof(jAtab[0]));

  const auto t0     = Clock::now();
  const auto budget = std::chrono::milliseconds(16500);

  int  round = 0;
  bool found = false;

  while (!found && (Clock::now() - t0) < budget &&
         !g_stop.load(std::memory_order_relaxed)) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    unsigned jb = jBtab[(round - 1) % NB];
    unsigned ja = jAtab[((round - 1) / NB) % NA];
    unsigned sc = (unsigned)((((round - 1) / (NB * NA)) % 2));

    for (auto p : ps) {
      p->jB.store(jb, std::memory_order_relaxed);
      p->jA.store(ja, std::memory_order_relaxed);
      p->scratch_on.store(sc, std::memory_order_relaxed);
    }

    for (int k = 0; k < 4; ++k) {                 // ~20 ms per configuration
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      if (g_bug.load(std::memory_order_acquire)) { found = true; break; }
      if ((Clock::now() - t0) >= budget) break;
    }
  }

  if (found) {
    std::fprintf(stderr, "failure first observed in round %d\n", round);
    std::fflush(stderr);
    fail("lost wakeup: the waiter was parked while the predicate had already "
         "been published before notify_one() returned (missing seq_cst fence "
         "in prepare_wait())");
  }

  // ---- shutdown -----------------------------------------------------------
  g_stop.store(true, std::memory_order_release);

  bool all_out = false;
  auto ts = Clock::now();
  while (Clock::now() - ts < std::chrono::seconds(3)) {
    int c = 0;
    for (auto p : ps) {
      c += p->waiter_exited.load(std::memory_order_acquire);
      c += p->notifier_exited.load(std::memory_order_acquire);
    }
    if (c == 2 * G) { all_out = true; break; }
    for (auto p : ps) {
      if (!p->waiter_exited.load(std::memory_order_acquire)) p->nf.notify_all();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  uint64_t total = 0, abandoned = 0;
  for (auto p : ps) {
    total     += p->iters.load(std::memory_order_relaxed);
    abandoned += (p->bug.load(std::memory_order_relaxed) == 2);
  }

  if (!all_out) {
    std::fprintf(stderr,
      "no lost wakeup observed in %d rounds, %llu litmus iterations "
      "(forced exit, %llu pair(s) abandoned)\n",
      round, (unsigned long long)total, (unsigned long long)abandoned);
    std::fflush(stderr);
    for (auto& t : th) t.detach();
    std::_Exit(0);
  }

  for (auto& t : th) t.join();
  std::fprintf(stderr,
    "no lost wakeup observed in %d rounds, %llu litmus iterations "
    "(%llu pair(s) abandoned)\n",
    round, (unsigned long long)total, (unsigned long long)abandoned);
  std::fflush(stderr);
  return 0;
}

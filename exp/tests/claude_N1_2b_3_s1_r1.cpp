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

#include <cstdint>

// ---------------------------------------------------------------------------
// The notifier's two-phase protocol is a Dekker (store-buffer) pattern:
//
//   waiter                              notifier
//   ------                              --------
//   state += PREWAITER_INC  (relaxed)   predicate = 1          (relaxed)
//   <sequentially consistent fence>     <sequentially consistent fence>
//   load predicate                      load state
//
// Exactly one of the two sides must see the other.  That guarantee comes
// *only* from the pair of seq_cst fences.  Therefore the test must drive the
// protocol through a real predicate and must NOT add any extra
// synchronisation after prepare_wait() (a release store observed by the
// notifier would supply the missing ordering and hide the defect).
//
// To make the nanosecond-wide window hit often, the notifier delay is tuned
// by feedback: the waiter reports which side won the race, and the notifier
// moves its delay one tick towards the 50/50 crossing point.  The system then
// hovers exactly on the boundary for millions of iterations.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

constexpr int STALL_MS  = 2500;    // only reachable on a lost wakeup
constexpr int ROUND_MS  = 60;      // work per printed round
constexpr int BUDGET_MS = 16500;   // stop launching new rounds after this

inline void relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// ~1 cycle per tick: fine-grained delay so the race window can be swept
inline void tiny_spin(unsigned n) {
  for (unsigned i = 0; i < n; ++i) {
#if defined(__GNUC__)
    __asm__ __volatile__("" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
  }
}

inline uint32_t xr(uint32_t& s) {
  s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s;
}

struct Pair {
  tf::NonblockingNotifier* nf = nullptr;
  int      flavor = 0;
  uint32_t seed   = 1u;
  int      jstart = 0;

  alignas(128) std::atomic<uint64_t> go{0};        // gate: release iteration k
  alignas(128) std::atomic<uint64_t> wdone{0};     // waiter finished iteration
  alignas(128) std::atomic<uint64_t> ndone{0};     // notification issued
  alignas(128) std::atomic<unsigned> pred{0};      // the wait predicate
  alignas(128) std::atomic<unsigned> outcome{0};   // 1 = waiter saw predicate
  alignas(128) std::atomic<uint64_t> progress{0};  // monitored by main
  alignas(128) std::atomic<int>      stop{0};
  alignas(128) std::atomic<int>      exited{0};
  alignas(128) std::atomic<int>      jend{0};      // converged delay
  alignas(128) std::atomic<uint64_t> iters{0};
};

std::atomic<uint64_t> g_total_iters{0};

void waiter_fn(Pair* p) {
  uint64_t k = 0;
  for (;;) {
    unsigned spins = 0;
    while (p->go.load(std::memory_order_acquire) <= k) {
      relax();
      if (((++spins) & 0xFFFFu) == 0) std::this_thread::yield();
    }
    if (p->stop.load(std::memory_order_relaxed)) break;

    unsigned res;
    // ---- exactly the protocol documented by the notifier ------------------
    if (p->pred.load(std::memory_order_relaxed) != 0) {
      res = 1;                                  // predicate already true
    }
    else {
      p->nf->prepare_wait(0);
      if (p->pred.load(std::memory_order_relaxed) != 0) {
        p->nf->cancel_wait(0);
        res = 1;                                // waiter won the race
      }
      else {
        p->nf->commit_wait(0);                  // must never be lost
        res = 0;                                // notifier won the race
      }
    }
    // -----------------------------------------------------------------------
    p->outcome.store(res, std::memory_order_relaxed);
    p->wdone.store(k + 1, std::memory_order_release);
    ++k;
  }
  p->exited.fetch_add(1, std::memory_order_release);
}

void notifier_fn(Pair* p, clk::time_point deadline) {
  uint64_t k = 0;
  uint32_t s = p->seed;
  int j = p->jstart;

  for (;; ++k) {
    if ((k & 63u) == 0 && clk::now() >= deadline) break;

    p->pred.store(0, std::memory_order_relaxed);
    p->go.store(k + 1, std::memory_order_release);   // release the waiter

    int jj = j + static_cast<int>(xr(s) % 9u) - 4;   // noise around the point
    if (jj < 0) jj = 0;
    tiny_spin(static_cast<unsigned>(jj));

    p->pred.store(1, std::memory_order_relaxed);     // set predicate ...
    switch (p->flavor) {                             // ... then notify
      case 0:  p->nf->notify_one();  break;
      case 1:  p->nf->notify_all();  break;
      default: p->nf->notify_n(1);   break;
    }
    p->ndone.store(k + 1, std::memory_order_release);

    unsigned spins = 0;
    while (p->wdone.load(std::memory_order_acquire) != k + 1) {
      relax();
      if (((++spins) & 0xFFFFu) == 0) std::this_thread::yield();
    }

    // feedback: steer the delay to the 50/50 crossing of the two events
    if (p->outcome.load(std::memory_order_relaxed)) j += 1 + static_cast<int>(xr(s) % 3u);
    else                                            j -= 1 + static_cast<int>(xr(s) % 3u);
    if (j < 0)      j = 0;
    if (j > 200000) j = 200000;

    p->progress.store(k + 1, std::memory_order_relaxed);
  }

  p->jend.store(j, std::memory_order_relaxed);
  p->iters.store(k, std::memory_order_relaxed);
  g_total_iters.fetch_add(k, std::memory_order_relaxed);

  p->stop.store(1, std::memory_order_relaxed);
  p->go.store(k + 1, std::memory_order_release);     // let the waiter leave
  p->exited.fetch_add(1, std::memory_order_release);
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 2;
  int P = static_cast<int>(hc / 2);
  if (P < 1) P = 1;
  if (P > 4) P = 4;

  std::vector<int> carry(static_cast<size_t>(P), 0);
  const auto t0 = clk::now();

  for (int r = 0; ; ++r) {

    if (clk::now() - t0 > std::chrono::milliseconds(BUDGET_MS)) break;

    std::fprintf(stderr, "ROUND %d\n", r);

    // leaked on purpose: on a buggy implementation a waiter may still be
    // parked when we exit, and we do not want the destructor assertion to
    // mask the reported reason.
    std::vector<Pair*> pairs(static_cast<size_t>(P));
    for (int i = 0; i < P; ++i) {
      Pair* p   = new Pair();
      p->nf     = new tf::NonblockingNotifier(2);
      p->flavor = (r + i) % 3;
      p->seed   = 0x9e3779b9u * static_cast<uint32_t>(r * 131 + i + 1) + 12345u;
      if (p->seed == 0) p->seed = 1u;
      p->jstart = carry[static_cast<size_t>(i)];
      pairs[static_cast<size_t>(i)] = p;
    }

    const auto deadline = clk::now() + std::chrono::milliseconds(ROUND_MS);

    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(2 * P));
    for (int i = 0; i < P; ++i) {
      ths.emplace_back(waiter_fn,   pairs[static_cast<size_t>(i)]);
      ths.emplace_back(notifier_fn, pairs[static_cast<size_t>(i)], deadline);
    }

    // ---- monitor: a lost wakeup shows up as a pair that stops progressing --
    std::vector<uint64_t>        last(static_cast<size_t>(P), 0);
    std::vector<clk::time_point> chg(static_cast<size_t>(P), clk::now());

    for (;;) {
      bool all_done = true;
      const auto now = clk::now();

      for (int i = 0; i < P; ++i) {
        Pair* p = pairs[static_cast<size_t>(i)];
        if (p->exited.load(std::memory_order_acquire) >= 2) continue;
        all_done = false;

        const uint64_t cur = p->progress.load(std::memory_order_relaxed);
        if (cur != last[static_cast<size_t>(i)]) {
          last[static_cast<size_t>(i)] = cur;
          chg[static_cast<size_t>(i)]  = now;
        }
        else if (now - chg[static_cast<size_t>(i)] >
                 std::chrono::milliseconds(STALL_MS)) {
          const uint64_t nd = p->ndone.load(std::memory_order_acquire);
          const uint64_t wd = p->wdone.load(std::memory_order_acquire);
          const unsigned pr = p->pred.load(std::memory_order_relaxed);
          const size_t   nw = p->nf->num_waiters();
          std::fprintf(stderr,
            "pair %d stalled: iter=%llu ndone=%llu wdone=%llu pred=%u parked=%zu\n",
            i, (unsigned long long)cur, (unsigned long long)nd,
            (unsigned long long)wd, pr, nw);

          if (nd > wd && pr != 0) {
            fail("lost wakeup: the waiter never returned from commit_wait() "
                 "although the predicate was set and a notification was issued "
                 "afterwards (missing sequentially-consistent ordering between "
                 "prepare_wait() and the predicate re-check)");
          }
          fail("the two-phase wait protocol made no progress for seconds "
               "(waiter stuck inside the notifier)");
        }
      }

      if (all_done) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    for (auto& t : ths) t.join();

    for (int i = 0; i < P; ++i) {
      Pair* p = pairs[static_cast<size_t>(i)];
      carry[static_cast<size_t>(i)] = p->jend.load(std::memory_order_relaxed);
      if (p->nf->num_waiters() != 0) {
        fail("notifier still reports a parked waiter after every notification "
             "was delivered and all threads left the protocol");
      }
    }
  }

  std::fprintf(stderr, "no bug detected (%llu protocol iterations)\n",
               (unsigned long long)g_total_iters.load());
  return 0;
}

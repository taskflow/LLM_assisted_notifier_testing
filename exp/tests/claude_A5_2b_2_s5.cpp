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

#include <memory>
#include <cstdint>

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;

#if defined(__GNUC__) || defined(__clang__)
  #define NOP_BARRIER() __asm__ __volatile__("" ::: "memory")
#else
  #define NOP_BARRIER() std::atomic_signal_fence(std::memory_order_seq_cst)
#endif

static inline void cpu_relax() {
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
  __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
  __asm__ __volatile__("yield" ::: "memory");
#else
  NOP_BARRIER();
#endif
}

// cycle-granular delay used to sweep the alignment of the two racing threads
static inline void tiny_delay(uint64_t n) {
  for (uint64_t i = 0; i < n; ++i) NOP_BARRIER();
}

struct Line { alignas(128) std::atomic<uint64_t> v{0}; };

struct Pair {
  alignas(128) std::atomic<uint64_t> arrive{0};   // 2-thread rendezvous barrier
  alignas(128) std::atomic<uint64_t> pred{0};     // the user predicate (relaxed)
  alignas(128) std::atomic<uint64_t> wdone{0};    // attempts finished by waiter
  alignas(128) std::atomic<uint64_t> ndone{0};    // attempts finished by notifier
  alignas(128) std::atomic<int>      in_commit{0};// waiter is inside commit_wait
  alignas(128) tf::AtomicNotifier*   nf{nullptr};
  Line*    scratch{nullptr};                      // private cold memory
  uint64_t nmask{0};
  // written only by the waiter thread, read after join
  uint64_t n_fast{0}, n_cancel{0}, n_commit{0};
};

static std::atomic<uint64_t> g_go{0};
static std::atomic<int>      g_quit{0};
static std::atomic<uint64_t> g_round_done{0};
static uint64_t              g_apr = 4000;   // attempts per round

static void barrier2(Pair* p, uint64_t a) {
  const uint64_t target = 2 * (a + 1);
  p->arrive.fetch_add(1, std::memory_order_acq_rel);
  unsigned spins = 0;
  while (p->arrive.load(std::memory_order_acquire) < target) {
    if (++spins < 4096) cpu_relax();
    else { spins = 0; std::this_thread::yield(); }
  }
}

// ---- waiting thread: exactly the documented usage pattern ------------------
static void waiter_fn(Pair* p) {
  uint64_t a = 0, round = 0;
  for (;;) {
    while (g_go.load(std::memory_order_acquire) <= round) {
      if (g_quit.load(std::memory_order_acquire)) return;
      std::this_thread::yield();
    }
    for (uint64_t k = 0; k < g_apr; ++k, ++a) {
      barrier2(p, a);
      const uint64_t dn    = a & 31;
      const uint64_t delta = (a >> 5) & 255;
      tiny_delay(dn + delta);                 // arrive just after the notifier

      if (p->pred.load(std::memory_order_relaxed) > a) {
        ++p->n_fast;                          // predicate already visible
      }
      else {
        p->nf->prepare_wait(0);
        if (p->pred.load(std::memory_order_relaxed) > a) {
          p->nf->cancel_wait(0);
          ++p->n_cancel;
        }
        else {
          ++p->n_commit;
          p->in_commit.store(1, std::memory_order_release);
          p->nf->commit_wait(0);              // <-- may block forever if buggy
          p->in_commit.store(0, std::memory_order_release);
        }
      }
      p->wdone.store(a + 1, std::memory_order_release);
    }
    ++round;
    g_round_done.fetch_add(1, std::memory_order_release);
  }
}

// ---- notifying thread -----------------------------------------------------
static void notifier_fn(Pair* p) {
  uint64_t a = 0, round = 0;
  for (;;) {
    while (g_go.load(std::memory_order_acquire) <= round) {
      if (g_quit.load(std::memory_order_acquire)) return;
      std::this_thread::yield();
    }
    for (uint64_t k = 0; k < g_apr; ++k, ++a) {
      barrier2(p, a);
      tiny_delay(a & 31);

      // Stuff the store buffer with cold stores to private lines: x86 retires
      // stores in order, so the relaxed predicate store below stays invisible
      // to the waiter for hundreds of ns, widening the Dekker race window.
      for (uint64_t i = 0; i < 8; ++i) {
        const uint64_t idx =
          ((a * 7919ull + i * 4093ull) * 2654435761ull) & p->nmask;
        p->scratch[idx].v.store(a + 1, std::memory_order_relaxed);
      }

      p->pred.store(a + 1, std::memory_order_relaxed);  // predicate = true
      p->nf->notify_one();                              // must not lose the waiter

      p->ndone.store(a + 1, std::memory_order_release);
    }
    ++round;
    g_round_done.fetch_add(1, std::memory_order_release);
  }
}

static uint64_t progress(std::vector<std::unique_ptr<Pair>>& ps) {
  uint64_t s = 0;
  for (auto& p : ps) {
    s += p->wdone.load(std::memory_order_relaxed)
       + p->ndone.load(std::memory_order_relaxed);
  }
  return s;
}

// Called when global progress has stalled. Either proves a lost wakeup and
// fails, or returns if the stall was merely a scheduling hiccup.
static void investigate(std::vector<std::unique_ptr<Pair>>& ps, uint64_t round) {
  std::this_thread::sleep_for(milliseconds(500));   // let things settle

  std::vector<size_t>   suspects;
  std::vector<uint64_t> wsnap;
  for (size_t i = 0; i < ps.size(); ++i) {
    Pair* p = ps[i].get();
    const uint64_t wd = p->wdone.load(std::memory_order_acquire);
    const uint64_t nd = p->ndone.load(std::memory_order_acquire);
    const uint64_t pr = p->pred.load(std::memory_order_acquire);
    const int      ic = p->in_commit.load(std::memory_order_acquire);
    // signature: waiter is inside commit_wait for attempt wd, while the
    // notifier already published the predicate for that attempt and returned
    // from notify_one(); and the waiter is still registered on the notifier.
    if (ic == 1 && nd >= wd + 1 && pr >= wd + 1 && p->nf->num_waiters() != 0) {
      suspects.push_back(i);
      wsnap.push_back(wd);
    }
  }

  if (!suspects.empty()) {
    std::fprintf(stderr,
      "round %llu: %zu pair(s) stuck in commit_wait with the predicate already "
      "set and notify_one() returned; probing with notify_all()\n",
      (unsigned long long)round, suspects.size());
    for (size_t j = 0; j < suspects.size(); ++j) {
      ps[suspects[j]]->nf->notify_all();
    }
    for (int t = 0; t < 50; ++t) {
      std::this_thread::sleep_for(milliseconds(10));
      for (size_t j = 0; j < suspects.size(); ++j) {
        if (ps[suspects[j]]->wdone.load(std::memory_order_acquire) > wsnap[j]) {
          fail("lost wakeup: waiter stayed blocked in commit_wait although the "
               "predicate was set and notify_one() had already returned; it "
               "resumed only after an extra notify_all()");
        }
      }
    }
    fail("lost wakeup: waiter permanently blocked in commit_wait although the "
         "predicate was set and notify_one() had already returned");
  }

  // No lost-wakeup signature: give a slow/loaded machine extra grace.
  const uint64_t before = progress(ps);
  for (int t = 0; t < 300; ++t) {
    std::this_thread::sleep_for(milliseconds(10));
    if (progress(ps) != before) return;            // it was only a hiccup
  }
  fail("no progress for several seconds: notifier/waiter threads are deadlocked");
}

int main() {
  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 2;
  size_t P = hw / 2;
  if (P < 1) P = 1;
  if (P > 8) P = 8;

  const size_t NLINES = 16384;                    // 2 MB of cold lines per pair

  std::vector<std::unique_ptr<tf::AtomicNotifier>> nfs;
  std::vector<std::unique_ptr<Line[]>>             scratch;
  std::vector<std::unique_ptr<Pair>>               pairs;

  for (size_t i = 0; i < P; ++i) {
    nfs.emplace_back(new tf::AtomicNotifier(1));  // one dedicated notifier/pair
    scratch.emplace_back(new Line[NLINES]);
    std::unique_ptr<Pair> p(new Pair());
    p->nf      = nfs[i].get();
    p->scratch = scratch[i].get();
    p->nmask   = NLINES - 1;
    pairs.push_back(std::move(p));
  }

  std::fprintf(stderr,
    "config: pairs=%zu (threads=%zu) attempts/round=%llu\n",
    P, 2 * P, (unsigned long long)g_apr);

  std::vector<std::thread> th;
  th.reserve(2 * P);
  for (size_t i = 0; i < P; ++i) {
    th.emplace_back(waiter_fn,   pairs[i].get());
    th.emplace_back(notifier_fn, pairs[i].get());
  }

  const auto t0     = clk::now();
  const auto budget = std::chrono::seconds(12);
  const uint64_t NT = 2 * (uint64_t)P;

  uint64_t round = 0;
  for (;; ++round) {
    if (clk::now() - t0 > budget) break;

    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)round);

    g_go.store(round + 1, std::memory_order_release);
    const uint64_t target = (round + 1) * NT;

    uint64_t last        = progress(pairs);
    auto     last_change = clk::now();

    while (g_round_done.load(std::memory_order_acquire) < target) {
      std::this_thread::sleep_for(milliseconds(2));
      const uint64_t cur = progress(pairs);
      if (cur != last) {
        last = cur;
        last_change = clk::now();
      }
      else if (clk::now() - last_change > milliseconds(3000)) {
        investigate(pairs, round);        // may call fail()
        last        = progress(pairs);
        last_change = clk::now();
      }
    }
  }

  g_quit.store(1, std::memory_order_release);
  for (auto& t : th) t.join();

  uint64_t fast = 0, cancel = 0, commit = 0;
  for (auto& p : pairs) { fast += p->n_fast; cancel += p->n_cancel; commit += p->n_commit; }
  std::fprintf(stderr,
    "no bug found: rounds=%llu attempts=%llu (fastpath=%llu cancel=%llu blocked=%llu)\n",
    (unsigned long long)round,
    (unsigned long long)(fast + cancel + commit),
    (unsigned long long)fast, (unsigned long long)cancel,
    (unsigned long long)commit);

  return 0;
}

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
// Lost-wakeup stress test for tf::NonblockingNotifier
// ---------------------------------------------------------------------------

#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

#if defined(__GNUC__)
  #define TT_BARRIER() __asm__ __volatile__("" ::: "memory")
#else
  static volatile unsigned tt_sink = 0u;
  #define TT_BARRIER() (void)(tt_sink = tt_sink + 1u)
#endif

inline void cpu_relax() {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
  __asm__ __volatile__("pause" ::: "memory");
#elif defined(__GNUC__) && defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  TT_BARRIER();
#endif
}

// very fine-grained delay (~1-3 cycles per unit) used to sweep the race window
inline void tiny_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) { TT_BARRIER(); }
}

struct alignas(64) Pair {
  // predicate: written by the producer, read by the waiter (relaxed on purpose)
  alignas(64) std::atomic<unsigned> pred{0};
  // handshake acknowledgement from the waiter
  alignas(64) std::atomic<uint64_t> ack{0};
  alignas(64) std::atomic<unsigned> stopf{0};
  alignas(64) std::atomic<unsigned> wdone{0};
  alignas(64) std::atomic<unsigned> aborted{0};
  // round control
  alignas(64) std::atomic<uint64_t> go{0};
  alignas(64) std::atomic<uint64_t> done{0};
  alignas(64) std::atomic<uint64_t> hs{0};   // handshakes completed
  alignas(64) unsigned base{0};
  uint64_t iters{0};
  unsigned use_all{0};
  tf::NonblockingNotifier* n{nullptr};
};

// The waiter follows exactly the documented two-phase protocol.
void waiter_fn(Pair* p) {
  const size_t wid = 0;
  for(;;) {
    // predicate true -> consume and acknowledge
    if(p->pred.load(std::memory_order_relaxed) == 1u) {
      p->pred.store(0u, std::memory_order_relaxed);
      p->ack.fetch_add(1u, std::memory_order_release);
      continue;
    }
    if(p->stopf.load(std::memory_order_relaxed)) {
      break;
    }
    p->n->prepare_wait(wid);
    // this load is the one that must not be reordered before the pre-wait RMW
    if(p->pred.load(std::memory_order_relaxed) == 1u ||
       p->stopf.load(std::memory_order_relaxed)) {
      p->n->cancel_wait(wid);
      continue;
    }
    p->n->commit_wait(wid);
  }
  p->wdone.store(1u, std::memory_order_release);
}

// Waits for the acknowledgement of one handshake.
// Returns true if acknowledged, false if we gave up (never a bug report).
bool wait_ack(Pair* p, uint64_t expect) {

  // fast path: pure spin
  for(int i = 0; i < 40000; ++i) {
    if(p->ack.load(std::memory_order_acquire) >= expect) return true;
    cpu_relax();
  }

  int suspicions = 0;
  auto t0 = clk::now();

  for(;;) {
    if(p->ack.load(std::memory_order_acquire) >= expect) return true;
    if(p->stopf.load(std::memory_order_relaxed))          return false;

    if(clk::now() - t0 >= std::chrono::milliseconds(1000)) {
      // Confirm a *stable* lost wakeup:
      //   notify_*() has already returned, the predicate is still set, and the
      //   only waiter of this notifier is parked.  With a correct notifier this
      //   combination cannot persist: the waiter either observes the predicate
      //   after prepare_wait(), or the notifier observes its pre-wait ticket.
      bool stuck = true;
      for(int k = 0; k < 20; ++k) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        if(p->ack.load(std::memory_order_acquire) >= expect)  { stuck = false; break; }
        if(p->pred.load(std::memory_order_relaxed) != 1u)     { stuck = false; break; }
        if(p->n->num_waiters() == 0)                          { stuck = false; break; }
        if(p->stopf.load(std::memory_order_relaxed))          { stuck = false; break; }
      }
      if(stuck) {
        fail("lost wakeup: waiter stays parked although the predicate was set "
             "before notify() and notify() has returned");
      }
      if(++suspicions >= 3) {
        p->aborted.store(1u, std::memory_order_relaxed);
        return false;                 // give up quietly, never a false report
      }
      t0 = clk::now();
    }
    std::this_thread::yield();
  }
}

void driver_fn(Pair* p) {

  uint64_t gen = 0;

  for(;;) {
    // wait for the next round
    while(p->go.load(std::memory_order_acquire) == gen) {
      if(p->stopf.load(std::memory_order_relaxed)) return;
      std::this_thread::yield();
    }
    gen = p->go.load(std::memory_order_acquire);

    const uint64_t iters   = p->iters;
    const unsigned base    = p->base;
    const unsigned use_all = p->use_all;
    uint64_t local_hs      = 0;

    const auto rstart = clk::now();

    for(uint64_t i = 0; i < iters; ++i) {

      if(p->stopf.load(std::memory_order_relaxed) ||
         p->aborted.load(std::memory_order_relaxed)) break;

      // sweep the tiny window between the waiter's pre-wait RMW and its
      // predicate re-check; occasionally let it park completely
      unsigned d = static_cast<unsigned>((base + 37u * static_cast<unsigned>(i)) & 255u);
      if((i & 63u) == 0u) d += 3000u;
      tiny_delay(d);

      const uint64_t expect = p->ack.load(std::memory_order_relaxed) + 1;

      // publish the work item, then notify (notify_* starts with a seq_cst fence)
      p->pred.store(1u, std::memory_order_relaxed);
      if(use_all) p->n->notify_all();
      else        p->n->notify_one();

      if(!wait_ack(p, expect)) break;
      ++local_hs;

      if((i & 511u) == 511u &&
         clk::now() - rstart > std::chrono::milliseconds(25)) break;
    }

    p->hs.fetch_add(local_hs, std::memory_order_relaxed);
    p->done.store(gen, std::memory_order_release);
  }
}

} // namespace

int main() {

  const auto t_start = clk::now();

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  unsigned P = hw / 2;
  if(P < 2) P = 2;
  if(P > 8) P = 8;

  // everything is leaked on purpose so that exit() from a worker thread is safe
  std::vector<Pair*> pairs;
  pairs.reserve(P);
  for(unsigned i = 0; i < P; ++i) {
    Pair* p = new Pair();
    p->n = new tf::NonblockingNotifier(1);   // exactly one waiter per notifier
    pairs.push_back(p);
  }

  std::vector<std::thread> ths;
  ths.reserve(2 * P);
  for(unsigned i = 0; i < P; ++i) {
    ths.emplace_back(waiter_fn, pairs[i]);
    ths.emplace_back(driver_fn, pairs[i]);
  }

  const auto budget = std::chrono::milliseconds(14000);  // stop starting rounds
  const auto hard   = std::chrono::milliseconds(20000);  // absolute cut-off

  uint64_t round = 0;
  bool aborted = false;

  while(clk::now() - t_start < budget) {

    ++round;
    std::fprintf(stderr, "ROUND %llu\n", static_cast<unsigned long long>(round));

    for(unsigned i = 0; i < P; ++i) {
      pairs[i]->base    = static_cast<unsigned>((round * 17u + i * 53u) & 255u);
      pairs[i]->iters   = 100000;
      pairs[i]->use_all = static_cast<unsigned>(round & 1u);  // notify_one / notify_all
      pairs[i]->go.store(round, std::memory_order_release);
    }

    bool timed_out = false;
    for(;;) {
      bool all = true;
      for(auto p : pairs) {
        if(p->done.load(std::memory_order_acquire) != round) { all = false; break; }
      }
      if(all) break;
      if(clk::now() - t_start > hard) { timed_out = true; break; }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if(timed_out) break;

    for(auto p : pairs) {
      if(p->aborted.load(std::memory_order_relaxed)) aborted = true;
    }
    if(aborted) break;
  }

  // ---- shutdown -----------------------------------------------------------
  for(auto p : pairs) p->stopf.store(1u, std::memory_order_release);

  const auto sd = clk::now();
  bool all_done = false;
  while(clk::now() - sd < std::chrono::milliseconds(3000)) {
    for(auto p : pairs) p->n->notify_all();
    all_done = true;
    for(auto p : pairs) {
      if(p->wdone.load(std::memory_order_acquire) == 0u) { all_done = false; break; }
    }
    if(all_done) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  if(all_done) {
    for(auto& t : ths) t.join();
  }
  else {
    for(auto& t : ths) t.detach();   // all shared state is leaked; safe
  }

  uint64_t total = 0;
  for(auto p : pairs) total += p->hs.load(std::memory_order_relaxed);
  std::fprintf(stderr,
    "no lost wakeup observed: pairs=%u rounds=%llu handshakes=%llu%s\n",
    P, static_cast<unsigned long long>(round),
    static_cast<unsigned long long>(total),
    aborted ? " (a pair aborted without a confirmed violation)" : "");

  return 0;
}

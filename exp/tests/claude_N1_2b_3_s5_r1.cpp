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

#include <memory>
#include <cstdint>

// ---------------------------------------------------------------------------
// The protocol under test (store-buffer pattern):
//
//   waiter                               notifier
//   ------                               --------
//   prepare_wait(id)                     predicate.store(1, relaxed)
//     fetch_add(PREWAITER_INC, relaxed)  notify_one()
//     fence(seq_cst)   <-- must be!        fence(seq_cst)
//   if(predicate.load(relaxed))            state.load()
//     cancel_wait(id)
//   else
//     commit_wait(id)   // parks
//
// A seq_cst fence on *both* sides makes it impossible for the waiter to miss
// the predicate AND the notifier to miss the pre-waiter.  If the waiter's
// fence is weakened, both can miss each other and the waiter parks forever.
//
// Therefore: NO seq_cst handshake of our own anywhere between prepare_wait()
// and the predicate re-check -- that would supply the missing barrier and
// mask the bug (which is what the previous test did).
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

constexpr unsigned STOPV = 0xFFFFFFFFu;

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// tiny, compiler-visible delay (tens of nanoseconds granularity)
inline void jitter(unsigned n) {
  for(unsigned i = 0; i < n; ++i) { volatile unsigned x = i; (void)x; }
}

struct Rng {
  uint32_t s;
  explicit Rng(uint32_t seed) : s(seed ? seed : 0x9E3779B9u) {}
  uint32_t operator()() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
};

struct Pair {
  alignas(64) tf::NonblockingNotifier nf;
  alignas(64) std::atomic<unsigned> pred{0};     // the user predicate
  alignas(64) std::atomic<uint64_t> bar{0};      // 2-thread barrier counter
  alignas(64) std::atomic<uint64_t> witer{0};    // iterations finished (waiter)
  alignas(64) std::atomic<uint64_t> niter{0};    // iterations finished (notifier)
  alignas(64) std::atomic<unsigned> go{0};       // round number / STOPV
  alignas(64) std::atomic<unsigned> wround{0};
  alignas(64) std::atomic<unsigned> nround{0};
  alignas(64) std::atomic<unsigned> kiter{0};    // iterations in this round
  alignas(64) std::atomic<unsigned> junk[8][16]; // store-buffer pressure
  Pair() : nf(1) {}
};

// waiter side ---------------------------------------------------------------
void waiter_fn(Pair* p, unsigned seed) {
  Rng rng(seed);
  uint64_t target = 0;
  for(unsigned r = 1; ; ++r) {
    unsigned g;
    for(;;) { g = p->go.load(std::memory_order_acquire); if(g >= r) break; cpu_relax(); }
    if(g == STOPV) break;
    const unsigned K = p->kiter.load(std::memory_order_relaxed);
    for(unsigned k = 0; k < K; ++k) {

      // ---- barrier A: both threads leave at (almost) the same instant ----
      target += 2;
      p->bar.fetch_add(1, std::memory_order_acq_rel);
      while(p->bar.load(std::memory_order_acquire) < target) cpu_relax();

      jitter(rng() & 31u);                       // scan the nanosecond window
      for(unsigned i = 0; i < 8; ++i) {          // keep the store buffer busy
        p->junk[i][0].store(k + i, std::memory_order_relaxed);
      }

      // ---- the two-phase wait, exactly as documented ----
      p->nf.prepare_wait(0);
      if(p->pred.load(std::memory_order_relaxed) != 0u) {
        p->nf.cancel_wait(0);
      }
      else {
        p->nf.commit_wait(0);                    // may park; must be woken
      }
      p->witer.fetch_add(1, std::memory_order_release);

      // ---- barrier B ----
      target += 2;
      p->bar.fetch_add(1, std::memory_order_acq_rel);
      while(p->bar.load(std::memory_order_acquire) < target) cpu_relax();
    }
    p->wround.store(r, std::memory_order_release);
  }
}

// notifier side -------------------------------------------------------------
void notifier_fn(Pair* p, unsigned seed) {
  Rng rng(seed);
  uint64_t target = 0;
  for(unsigned r = 1; ; ++r) {
    unsigned g;
    for(;;) { g = p->go.load(std::memory_order_acquire); if(g >= r) break; cpu_relax(); }
    if(g == STOPV) break;
    const unsigned K = p->kiter.load(std::memory_order_relaxed);
    for(unsigned k = 0; k < K; ++k) {

      p->pred.store(0u, std::memory_order_relaxed);   // reset before barrier A

      // ---- barrier A ----
      target += 2;
      p->bar.fetch_add(1, std::memory_order_acq_rel);
      while(p->bar.load(std::memory_order_acquire) < target) cpu_relax();

      jitter(rng() % 48u);
      p->pred.store(1u, std::memory_order_relaxed);   // predicate, then notify
      switch(rng() & 3u) {
        case 0:  p->nf.notify_all();  break;
        case 1:  p->nf.notify_n(1);   break;
        default: p->nf.notify_one();  break;
      }
      p->niter.fetch_add(1, std::memory_order_release);

      // ---- barrier B ----
      target += 2;
      p->bar.fetch_add(1, std::memory_order_acq_rel);
      while(p->bar.load(std::memory_order_acquire) < target) cpu_relax();
    }
    p->nround.store(r, std::memory_order_release);
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  unsigned P = hw / 2;
  if(P < 1) P = 1;
  if(P > 4) P = 4;

  std::vector<std::unique_ptr<Pair>> pairs;
  pairs.reserve(P);
  for(unsigned i = 0; i < P; ++i) pairs.push_back(std::make_unique<Pair>());

  std::vector<std::thread> ths;
  ths.reserve(2 * P);
  for(unsigned i = 0; i < P; ++i) {
    Pair* p = pairs[i].get();
    ths.emplace_back(waiter_fn,   p, 0x1234u + 7919u * (i + 1));
    ths.emplace_back(notifier_fn, p, 0x9ABCu + 104729u * (i + 1));
  }

  const auto t0 = clk::now();
  const int  MAX_ROUNDS = 1000000;
  unsigned   K = 64;                       // iterations per round (self-tuning)

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    if(clk::now() - t0 > std::chrono::seconds(15)) break;

    std::fprintf(stderr, "ROUND %d\n", r);

    for(auto& p : pairs) p->kiter.store(K, std::memory_order_relaxed);
    const auto rs = clk::now();
    for(auto& p : pairs) p->go.store(static_cast<unsigned>(r), std::memory_order_release);

    const auto deadline = clk::now() + std::chrono::seconds(4);
    for(;;) {
      bool all = true;
      for(auto& p : pairs) {
        if(p->wround.load(std::memory_order_acquire) != static_cast<unsigned>(r) ||
           p->nround.load(std::memory_order_acquire) != static_cast<unsigned>(r)) {
          all = false; break;
        }
      }
      if(all) break;

      if(clk::now() > deadline) {
        // Something is wedged.  Identify it, then rescue the threads so the
        // diagnosis can be printed without leaving the process in a bad state.
        Pair* stuck = nullptr;
        for(auto& p : pairs) {
          if(p->wround.load(std::memory_order_acquire) != static_cast<unsigned>(r) ||
             p->nround.load(std::memory_order_acquire) != static_cast<unsigned>(r)) {
            stuck = p.get(); break;
          }
        }
        uint64_t wi = stuck ? stuck->witer.load(std::memory_order_acquire) : 0;
        uint64_t ni = stuck ? stuck->niter.load(std::memory_order_acquire) : 0;
        unsigned pr = stuck ? stuck->pred.load(std::memory_order_acquire) : 0;
        size_t   nw = stuck ? stuck->nf.num_waiters() : 0;

        std::fprintf(stderr,
          "stall: witer=%llu niter=%llu pred=%u committed_waiters=%zu\n",
          (unsigned long long)wi, (unsigned long long)ni, pr, nw);

        auto rd = clk::now() + std::chrono::seconds(1);
        while(clk::now() < rd) {
          for(auto& p : pairs) p->nf.notify_all();
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        if(ni > wi && pr != 0u) {
          fail("lost wakeup: predicate was set and notify_* was issued, yet the "
               "waiter stayed parked in commit_wait() (prepare_wait/notify "
               "barrier pair failed to synchronize)");
        }
        fail("progress stalled inside the prepare_wait/commit_wait protocol");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }

    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                      clk::now() - rs).count();
    if(us < 15000 && K < (1u << 20))      K *= 2;
    else if(us > 40000 && K > 16)         K /= 2;
  }

  for(auto& p : pairs) p->go.store(STOPV, std::memory_order_release);
  for(auto& t : ths)   t.join();

  for(auto& p : pairs) {
    if(p->nf.num_waiters() != 0) {
      fail("a waiter is still registered as waiting after the test finished");
    }
    if(p->witer.load(std::memory_order_relaxed) !=
       p->niter.load(std::memory_order_relaxed)) {
      fail("waiter/notifier iteration counts diverged (missing wakeup)");
    }
  }

  return 0;
}

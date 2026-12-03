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
// Stress test for the Dekker-style handshake of tf::AtomicNotifier.
// ---------------------------------------------------------------------------

#include <memory>
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

inline void cpu_relax() noexcept {
#if defined(__i386__) || defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// fine grained (~1 cycle per iteration) delay that the compiler cannot remove
inline void tiny_delay(unsigned n) noexcept {
  for(unsigned i = 0; i < n; ++i) {
#if defined(__GNUC__)
    __asm__ __volatile__("" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
  }
}

constexpr uint64_t MAX_ROUNDS         = 1000000;
constexpr unsigned ATTEMPTS_PER_ROUND = 2000;

// outcomes published by the waiter
constexpr int OC_FAST   = 0;   // predicate already visible before prepare_wait
constexpr int OC_CANCEL = 1;   // predicate seen between prepare_wait and commit
constexpr int OC_COMMIT = 2;   // actually went into commit_wait()

struct Shared {
  std::atomic<uint64_t> round_go{0};
  std::atomic<uint64_t> round_done{0};
  std::atomic<int>      quit{0};
};

struct Pair {
  std::unique_ptr<tf::AtomicNotifier> nf;
  alignas(128) std::atomic<uint32_t> flag{0};    // the user predicate
  alignas(128) std::atomic<uint64_t> go{0};
  alignas(128) std::atomic<uint64_t> done{0};
  alignas(128) std::atomic<int>      phase{0};
  alignas(128) std::atomic<int>      outcome{0};
  alignas(128) std::atomic<int>      stop{0};
  alignas(128) uint64_t n_fast{0}, n_cancel{0}, n_commit{0};
  int last_base{0};
  char pad[128];
};

// ---------------------------------------------------------------------------
// waiter thread: the documented usage pattern
// ---------------------------------------------------------------------------
void waiter_main(Pair* p) {
  uint64_t seen = 0;
  for(;;) {
    ++seen;
    unsigned spins = 0;
    while(p->go.load(std::memory_order_acquire) < seen) {
      if(spins < 4096)      { cpu_relax();               ++spins; }
      else if(spins < 8192) { std::this_thread::yield(); ++spins; }
      else                  { std::this_thread::sleep_for(std::chrono::microseconds(100)); }
    }
    if(p->stop.load(std::memory_order_relaxed)) break;

    p->phase.store(1, std::memory_order_relaxed);

    if(p->flag.load(std::memory_order_relaxed) != 0) {
      ++p->n_fast;
      p->outcome.store(OC_FAST, std::memory_order_relaxed);
    }
    else {
      p->nf->prepare_wait(0);
      if(p->flag.load(std::memory_order_relaxed) != 0) {   // <-- the racing load
        p->nf->cancel_wait(0);
        ++p->n_cancel;
        p->outcome.store(OC_CANCEL, std::memory_order_relaxed);
      }
      else {
        ++p->n_commit;
        p->outcome.store(OC_COMMIT, std::memory_order_relaxed);
        p->phase.store(2, std::memory_order_relaxed);
        p->nf->commit_wait(0);                             // <-- may be lost
        p->phase.store(3, std::memory_order_relaxed);

        // once we are released, the predicate must become observable
        auto t0 = clk::now();
        unsigned s = 0;
        while(p->flag.load(std::memory_order_relaxed) == 0) {
          cpu_relax();
          if(((++s) & 0xFFFFu) == 0 && clk::now() - t0 > std::chrono::seconds(1)) {
            fail("commit_wait() returned although the predicate was never set "
                 "(a notification was consumed by the wrong waiter)");
          }
        }
      }
    }
    p->phase.store(4, std::memory_order_relaxed);
    p->done.store(seen, std::memory_order_release);
  }
}

// ---------------------------------------------------------------------------
// notifier thread: sets the predicate and notifies; also watches its partner
// ---------------------------------------------------------------------------
void notifier_main(Pair* p, size_t pid, Shared* sh) {

  uint64_t k = 0, r = 0;
  uint64_t s = 0x9E3779B97F4A7C15ull * (pid + 1) + 0x12345678ull;
  auto rng = [&s]() -> uint32_t {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return uint32_t(s >> 32);
  };

  int base = 128;   // adaptive delay: keeps the store on the race boundary

  for(;;) {
    ++r;
    unsigned spins = 0;
    while(sh->round_go.load(std::memory_order_acquire) < r) {
      if(spins < 1024) { cpu_relax(); ++spins; }
      else             { std::this_thread::sleep_for(std::chrono::microseconds(50)); }
    }
    if(sh->quit.load(std::memory_order_relaxed)) break;

    for(unsigned a = 0; a < ATTEMPTS_PER_ROUND; ++a) {
      ++k;

      const uint32_t rv = rng();
      int d;
      if((rv & 63u) == 0) {                       // occasional wide exploration
        d = int((rv >> 6) % unsigned(2 * base + 64));
      }
      else {                                      // narrow jitter around base
        d = base + int((rv >> 6) % 33u) - 16;
      }
      if(d < 0) d = 0;

      p->phase.store(0, std::memory_order_relaxed);
      p->flag.store(0, std::memory_order_relaxed);
      p->go.store(k, std::memory_order_release);  // release the waiter

      tiny_delay(unsigned(d));

      p->flag.store(1, std::memory_order_relaxed);   // predicate = true
      if(k & 1) p->nf->notify_one();
      else      p->nf->notify_all();

      // ---- wait for the partner, with lost-wakeup watchdog -----------------
      unsigned w = 0;
      bool rescued = false, timing = false;
      clk::time_point t0{}, tr{};

      while(p->done.load(std::memory_order_acquire) != k) {
        if(w < 2048)      { cpu_relax();               ++w; continue; }
        else if(w < 4096) { std::this_thread::yield(); ++w; continue; }

        if(!timing) { t0 = clk::now(); timing = true; }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        const auto now = clk::now();

        if(!rescued) {
          if(now - t0 > std::chrono::milliseconds(2500)) {
            const int    ph = p->phase.load(std::memory_order_relaxed);
            const size_t nw = p->nf->num_waiters();
            if(ph == 2 && nw > 0) {
              std::fprintf(stderr,
                "STALL pair=%zu attempt=%llu phase=%d registered_waiters=%zu "
                "delay=%d -> issuing rescue notify_all()\n",
                pid, (unsigned long long)k, ph, nw, d);
              std::fflush(stderr);
              rescued = true;
              tr = now;
              p->nf->notify_all();
            }
            else if(now - t0 > std::chrono::milliseconds(7000)) {
              fail("watchdog: waiter thread made no progress for 7s outside of "
                   "commit_wait() (deadlock or pathological scheduling)");
            }
          }
        }
        else {
          if(now - tr > std::chrono::milliseconds(1500)) {
            fail("lost wakeup: waiter is stuck in commit_wait() although the "
                 "predicate was set before notify() returned; even extra "
                 "notify_all() calls did not release it");
          }
          p->nf->notify_all();
        }
      }

      if(rescued) {
        fail("lost wakeup: waiter stayed blocked in commit_wait() although the "
             "predicate had been set before notify() was called; it only woke "
             "up after an additional rescue notify_all()");
      }

      // ---- adaptive control: stay exactly on the race boundary -------------
      const int oc = p->outcome.load(std::memory_order_relaxed);
      if(oc == OC_COMMIT) { if(base > 0)    --base; }   // store came too late
      else                { if(base < 6000) ++base; }   // store came too early
    }

    p->last_base = base;
    sh->round_done.fetch_add(1, std::memory_order_acq_rel);
  }

  // shut the partner down cleanly (waiter count must return to zero)
  p->stop.store(1, std::memory_order_relaxed);
  p->go.store(k + 1, std::memory_order_release);
}

} // namespace

int main() {

  static char errbuf[1 << 16];
  std::setvbuf(stderr, errbuf, _IOFBF, sizeof(errbuf));

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  size_t pairs = (hc >= 4) ? size_t(hc / 2) : size_t(1);
  if(pairs > 16) pairs = 16;

  Shared sh;

  std::vector<std::unique_ptr<Pair>> ps;
  ps.reserve(pairs);
  for(size_t i = 0; i < pairs; ++i) {
    auto p = std::make_unique<Pair>();
    p->nf = std::make_unique<tf::AtomicNotifier>(1);   // one waiter per notifier
    ps.push_back(std::move(p));
  }

  std::fprintf(stderr,
    "config: pairs=%zu threads=%zu attempts/round=%u\n",
    pairs, 2 * pairs, ATTEMPTS_PER_ROUND);
  std::fflush(stderr);

  std::vector<std::thread> th;
  th.reserve(2 * pairs);
  for(size_t i = 0; i < pairs; ++i) th.emplace_back(waiter_main,   ps[i].get());
  for(size_t i = 0; i < pairs; ++i) th.emplace_back(notifier_main, ps[i].get(), i, &sh);

  const auto start  = clk::now();
  const auto budget = std::chrono::milliseconds(10000);

  uint64_t r = 0;
  for(; r < MAX_ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)r);
    if((r & 31u) == 0) std::fflush(stderr);

    sh.round_go.store(r + 1, std::memory_order_release);

    const uint64_t target = uint64_t(pairs) * (r + 1);
    const auto t0 = clk::now();
    while(sh.round_done.load(std::memory_order_acquire) < target) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
      if(clk::now() - t0 > std::chrono::seconds(8)) {
        fail("watchdog: a round did not complete within 8s (threads are stuck)");
      }
    }

    if(clk::now() - start > budget) { ++r; break; }
  }

  sh.quit.store(1, std::memory_order_relaxed);
  sh.round_go.store(r + 2, std::memory_order_release);
  for(auto& t : th) t.join();

  uint64_t tf_ = 0, tc = 0, tw = 0;
  for(size_t i = 0; i < pairs; ++i) {
    tf_ += ps[i]->n_fast; tc += ps[i]->n_cancel; tw += ps[i]->n_commit;
  }
  std::fprintf(stderr,
    "no bug found: rounds=%llu attempts=%llu (fast=%llu cancel=%llu parked=%llu)\n",
    (unsigned long long)r,
    (unsigned long long)(tf_ + tc + tw),
    (unsigned long long)tf_, (unsigned long long)tc, (unsigned long long)tw);
  std::fflush(stderr);

  return 0;
}

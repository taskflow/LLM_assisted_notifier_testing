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

namespace {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// very short delay, ~1-2 cycles per iteration, not a memory barrier for the CPU
inline void tiny_delay(unsigned n) noexcept {
  for(unsigned i = 0; i < n; ++i) {
#if defined(__GNUC__)
    __asm__ __volatile__("" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
  }
}

struct Shared {
  tf::AtomicNotifier* ec = nullptr;
  int W = 2;

  // cumulative counters (target for round r is r * participants)
  alignas(128) std::atomic<uint64_t> round{0};
  alignas(128) std::atomic<uint64_t> b1{0};        // barrier entering phase B
  alignas(128) std::atomic<uint64_t> b2{0};        // barrier between phases
  alignas(128) std::atomic<uint64_t> doneB{0};     // waiters finishing phase B
  alignas(128) std::atomic<uint64_t> finished{0};  // every thread, end of round

  // per-round data (reset by main before publishing the round)
  alignas(128) std::atomic<int>      predB{0};     // predicate, phase B
  alignas(128) std::atomic<int>      predA{0};     // predicate, phase A
  alignas(128) std::atomic<int>      sawZero{0};   // #waiters seeing predB==0
  alignas(128) std::atomic<uint64_t> observed{0};  // (waiters seen by notifier)+1
  alignas(128) std::atomic<int>      blockedA{0};  // diagnostic
  alignas(128) std::atomic<int>      notifiedA{0}; // diagnostic
  alignas(128) std::atomic<bool>     stop{false};
};

inline void spin_barrier(std::atomic<uint64_t>& c, uint64_t target) noexcept {
  c.fetch_add(1, std::memory_order_acq_rel);
  while(c.load(std::memory_order_acquire) < target) cpu_relax();
}

inline uint32_t xorshift(uint32_t& x) noexcept {
  x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x;
}

void waiter_fn(Shared* s, int id) {
  const uint64_t P = (uint64_t)s->W + 1;
  uint32_t rng = 2463534242u ^ (uint32_t)((id + 1) * 2654435761u);
  uint64_t r = 0;

  for(;;) {
    ++r;
    while(s->round.load(std::memory_order_acquire) < r) {
      if(s->stop.load(std::memory_order_relaxed)) return;
      cpu_relax();
    }
    if(s->stop.load(std::memory_order_relaxed)) return;

    const unsigned mask = (r % 3 == 0) ? 15u : ((r % 3 == 1) ? 63u : 255u);

    // ------------------------------------------------------------------
    // Phase B: non-blocking store-buffer litmus on the registration path.
    // ------------------------------------------------------------------
    spin_barrier(s->b1, r * P);
    tiny_delay(xorshift(rng) & mask);

    bool registered = false, saw_zero = false;
    if(s->predB.load(std::memory_order_relaxed) == 0) {
      s->ec->prepare_wait((size_t)id);            // _state += 1 (+ fence)
      registered = true;
      saw_zero = (s->predB.load(std::memory_order_relaxed) == 0);
    }
    if(saw_zero) {
      // this waiter *would* have parked: the notifier must have seen us
      s->sawZero.fetch_add(1, std::memory_order_seq_cst);
      // do not deregister before the notifier sampled the waiter count
      while(s->observed.load(std::memory_order_acquire) == 0) cpu_relax();
    }
    if(registered) s->ec->cancel_wait((size_t)id);
    s->doneB.fetch_add(1, std::memory_order_acq_rel);

    // ------------------------------------------------------------------
    // Phase A: the real protocol with exactly one blocking waiter, so a
    // missed registration cannot be masked by another waiter.
    // ------------------------------------------------------------------
    spin_barrier(s->b2, r * P);
    if(id == 0) {
      tiny_delay(xorshift(rng) & mask);
      if(s->predA.load(std::memory_order_relaxed) == 0) {
        s->ec->prepare_wait(0);
        if(s->predA.load(std::memory_order_relaxed)) {
          s->ec->cancel_wait(0);
        }
        else {
          s->blockedA.store(1, std::memory_order_relaxed);
          s->ec->commit_wait(0);                   // must be woken
          s->blockedA.store(0, std::memory_order_relaxed);
        }
      }
    }

    s->finished.fetch_add(1, std::memory_order_acq_rel);
  }
}

void notifier_fn(Shared* s) {
  const uint64_t P = (uint64_t)s->W + 1;
  uint32_t rng = 88675123u;
  uint64_t r = 0;

  for(;;) {
    ++r;
    while(s->round.load(std::memory_order_acquire) < r) {
      if(s->stop.load(std::memory_order_relaxed)) return;
      cpu_relax();
    }
    if(s->stop.load(std::memory_order_relaxed)) return;

    const unsigned mask = (r % 3 == 0) ? 15u : ((r % 3 == 1) ? 63u : 255u);

    // -------- phase B --------
    spin_barrier(s->b1, r * P);
    tiny_delay(xorshift(rng) & mask);

    s->predB.store(1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);   // notifier side fence
    uint64_t nw = (uint64_t)s->ec->num_waiters();          // relaxed load of _state
    s->observed.store(nw + 1, std::memory_order_release);
    s->ec->notify_all();

    // -------- phase A --------
    spin_barrier(s->b2, r * P);
    tiny_delay(xorshift(rng) & mask);
    s->predA.store(1, std::memory_order_relaxed);
    s->ec->notify_all();
    s->notifiedA.store(1, std::memory_order_release);

    s->finished.fetch_add(1, std::memory_order_acq_rel);
  }
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  int W = (int)hc - 1;
  if(W < 2)  W = 2;
  if(W > 12) W = 12;

  tf::AtomicNotifier ec((size_t)W);

  Shared s;
  s.ec = &ec;
  s.W  = W;

  const uint64_t P = (uint64_t)W + 1;

  std::vector<std::thread> th;
  th.reserve((size_t)W + 1);
  for(int i = 0; i < W; ++i) th.emplace_back(waiter_fn, &s, i);
  th.emplace_back(notifier_fn, &s);

  const auto t_start = std::chrono::steady_clock::now();
  const auto budget  = std::chrono::seconds(15);
  const uint64_t MAXR = 200000;

  uint64_t r = 0;
  while(r < MAXR && (std::chrono::steady_clock::now() - t_start) < budget) {

    ++r;
    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)r);

    s.predB.store(0, std::memory_order_relaxed);
    s.predA.store(0, std::memory_order_relaxed);
    s.sawZero.store(0, std::memory_order_relaxed);
    s.observed.store(0, std::memory_order_relaxed);
    s.notifiedA.store(0, std::memory_order_relaxed);
    s.blockedA.store(0, std::memory_order_relaxed);
    s.round.store(r, std::memory_order_release);

    const uint64_t target = r * P;
    const auto t0 = std::chrono::steady_clock::now();
    unsigned spins = 0;

    while(s.finished.load(std::memory_order_acquire) < target) {
      if(++spins < 20000) {
        cpu_relax();
      }
      else {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
        if((std::chrono::steady_clock::now() - t0) > std::chrono::seconds(5)) {
          if(s.doneB.load(std::memory_order_acquire) < r * (uint64_t)W) {
            fail("round stalled during the non-blocking litmus phase "
                 "(a waiter never left prepare_wait/cancel_wait)");
          }
          if(s.blockedA.load(std::memory_order_relaxed) == 1 &&
             s.notifiedA.load(std::memory_order_acquire) == 1) {
            fail("lost wakeup: waiter is still parked in commit_wait although "
                 "the predicate was set and notify_all() was issued");
          }
          fail("round stalled: thread failed to make progress within 5s "
               "(lost wakeup in the notifier)");
        }
      }
    }

    // ---- store-buffer / Dekker check of the registration path ----
    const int      C   = s.sawZero.load(std::memory_order_relaxed);
    const uint64_t obs = s.observed.load(std::memory_order_relaxed);
    if(obs == 0) {
      fail("internal inconsistency: notifier did not publish its observation");
    }
    const uint64_t nw = obs - 1;
    if(nw < (uint64_t)C) {
      std::fprintf(stderr,
        "  notifier observed %llu registered waiter(s), but %d waiter(s) "
        "read the predicate as unset after prepare_wait\n",
        (unsigned long long)nw, C);
      fail("store-buffer violation in prepare_wait (missing seq_cst fence): "
           "notifier saw fewer registered waiters than the number of waiters "
           "that decided to block -> lost wakeup");
    }

    if(ec.num_waiters() != 0) {
      fail("waiter count did not return to zero at the end of a round");
    }
  }

  s.stop.store(true, std::memory_order_relaxed);
  s.round.store(r + 1, std::memory_order_release);
  for(auto& t : th) t.join();

  std::fprintf(stderr, "no bug found after %llu rounds\n",
               (unsigned long long)r);
  return 0;
}

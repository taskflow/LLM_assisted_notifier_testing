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

using clk = std::chrono::steady_clock;

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  __asm__ __volatile__("" ::: "memory");
#endif
}

// a PAUSE on modern x86 is ~100 cycles, a YIELD on arm is ~1 cycle;
// scale the jitter loop so that the swept delay covers a comparable time span
#if defined(__x86_64__) || defined(__i386__)
static constexpr uint32_t kDelayUnit = 1;
#else
static constexpr uint32_t kDelayUnit = 8;
#endif

static inline void spin_delay(uint32_t n) {
  while (n--) cpu_relax();
}

static inline uint32_t xs(uint32_t& x) {
  x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x;
}

static constexpr uint32_t kStop = 0xFFFFFFFFu;

// every counter on its own cache line
struct alignas(64) Slot {
  std::atomic<uint32_t> wturn{0};        char pad0[60];
  std::atomic<uint32_t> nturn{0};        char pad1[60];
  std::atomic<uint32_t> pred {0};        char pad2[60];
  tf::NonblockingNotifier* nf{nullptr};  char pad3[64 - sizeof(void*)];
};

// ---------------------------------------------------------------------------
// waiter: canonical two-phase wait protocol on predicate (pred >= i)
// ---------------------------------------------------------------------------
static void waiter_fn(Slot* s, uint32_t iters, uint32_t seed) {

  tf::NonblockingNotifier& nf = *s->nf;
  uint32_t rng = seed | 1u;

  for (uint32_t i = 1; i <= iters; ++i) {

    // publish "I am at iteration i" (this also acks iteration i-1)
    s->wturn.store(i, std::memory_order_relaxed);

    // rendezvous with the notifier thread
    for (;;) {
      uint32_t v = s->nturn.load(std::memory_order_relaxed);
      if (v == i)     break;
      if (v == kStop) return;          // round is over
      cpu_relax();
    }

    // small jitter; the loads also keep the predicate line resident in this
    // core's cache, which is what makes the racing store easy to miss
    uint32_t jw = xs(rng) & 3u;
    for (uint32_t k = 0; k < jw; ++k) {
      (void) s->pred.load(std::memory_order_relaxed);
      cpu_relax();
    }

    // ---- documented usage pattern -----------------------------------------
    for (;;) {
      if (s->pred.load(std::memory_order_relaxed) >= i) {
        break;                                     // predicate already true
      }
      nf.prepare_wait(0);
      if (s->pred.load(std::memory_order_relaxed) >= i) {
        nf.cancel_wait(0);
        break;
      }
      nf.commit_wait(0);                           // park until notified
    }
    // -----------------------------------------------------------------------
  }

  s->wturn.store(iters + 1, std::memory_order_relaxed);   // final ack
}

// ---------------------------------------------------------------------------
// notifier: set predicate, notify, then verify the waiter really wakes up
// ---------------------------------------------------------------------------
static void notifier_fn(Slot* s, uint32_t iters, uint32_t seed, uint32_t base,
                        int kind, int round, int pid, clk::time_point hard) {

  tf::NonblockingNotifier& nf = *s->nf;
  uint32_t rng = seed | 1u;

  for (uint32_t i = 1; i <= iters; ++i) {

    if ((i & 63u) == 0 && clk::now() >= hard) {
      s->nturn.store(kStop, std::memory_order_relaxed);   // release partner
      return;
    }

    // rendezvous
    while (s->wturn.load(std::memory_order_relaxed) != i) cpu_relax();
    s->nturn.store(i, std::memory_order_relaxed);

    // swept jitter: aim the predicate store at the instant the waiter is
    // executing prepare_wait()
    spin_delay((base + (xs(rng) & 15u)) * kDelayUnit);

    // ---- notifier side of the protocol ------------------------------------
    s->pred.store(i, std::memory_order_relaxed);
    if (kind == 0) nf.notify_one();
    else           nf.notify_all();
    // -----------------------------------------------------------------------

    // wait for the waiter to observe it
    auto t0 = clk::now();
    uint32_t spins = 0;
    int  confirms  = 0;
    bool rescued   = false;

    while (s->wturn.load(std::memory_order_relaxed) != i + 1) {
      cpu_relax();
      if ((++spins & 0x3FFu) == 0) {
        auto el = clk::now() - t0;
        if (el > std::chrono::milliseconds(200)) {
          // A committed (parked) waiter at this point is impossible for a
          // correct implementation: the notify above either consumed the
          // pre-waiter, popped+signalled the committed waiter, or the waiter
          // observed the predicate.  Confirm a few times to rule out a
          // transient view.
          if (nf.num_waiters() > 0) {
            if (++confirms >= 3) {
              std::fprintf(stderr,
                "pair=%d round=%d iter=%u kind=%d: predicate published and "
                "notification issued, but the waiter is still parked after "
                "%lld ms (num_waiters=%zu)\n",
                pid, round, i, kind,
                (long long)std::chrono::duration_cast<std::chrono::milliseconds>(el).count(),
                nf.num_waiters());
              fail("lost wakeup: waiter stayed parked after the predicate was "
                   "set and a notification was issued");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
          }
          else {
            confirms = 0;
          }
          if (el > std::chrono::seconds(3) && !rescued) {
            rescued = true;
            nf.notify_all();          // harmless rescue attempt
          }
          if (el > std::chrono::seconds(6)) {
            // not parked, yet no progress at all: cannot happen with a working
            // implementation; bail out rather than hang the harness.
            std::fprintf(stderr, "pair=%d round=%d iter=%u: no progress\n",
                         pid, round, i);
            fail("no progress: waiter never observed the published predicate");
          }
        }
        std::this_thread::yield();
      }
    }
  }

  s->nturn.store(kStop, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  size_t P = hw / 2;
  if (P < 1)  P = 1;
  if (P > 16) P = 16;

  std::vector<Slot> slots(P);
  for (size_t p = 0; p < P; ++p) {
    // intentionally leaked: avoids the destructor assert racing with exit()
    slots[p].nf = new tf::NonblockingNotifier(1);
  }

  const uint32_t ITERS = 6000;

  const auto t0          = clk::now();
  const auto t_new_round = t0 + std::chrono::milliseconds(14000);
  const auto t_hard      = t0 + std::chrono::milliseconds(15000);

  std::fprintf(stderr, "pairs=%zu iters/round=%u delay_unit=%u\n",
               P, ITERS, kDelayUnit);

  std::vector<std::thread> th;
  th.reserve(2 * P);

  for (int round = 1; ; ++round) {

    if (clk::now() >= t_new_round) break;

    std::fprintf(stderr, "ROUND %d\n", round);

    for (size_t p = 0; p < P; ++p) {
      slots[p].wturn.store(0, std::memory_order_relaxed);
      slots[p].nturn.store(0, std::memory_order_relaxed);
      slots[p].pred .store(0, std::memory_order_relaxed);
    }

    uint32_t base = (uint32_t)(round % 24) * 4u;   // coarse sweep of the window
    int      kind = (round % 4 == 0) ? 1 : 0;      // notify_all vs notify_one

    th.clear();
    for (size_t p = 0; p < P; ++p) {
      th.emplace_back(waiter_fn, &slots[p], ITERS,
                      (uint32_t)(round * 7919u + p * 104729u + 1u));
      th.emplace_back(notifier_fn, &slots[p], ITERS,
                      (uint32_t)(round * 104729u + p * 7919u + 3u),
                      base, kind, round, (int)p, t_hard);
    }
    for (auto& t : th) t.join();
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

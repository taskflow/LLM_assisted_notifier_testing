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
// Targeted litmus test for the prepare_wait() / notify() store-buffer race.
//
//   waiter   : RMW(_state)  [prepare_wait]  ... fence ...  load predicate
//   notifier : store predicate             ... fence ...  load _state
//
// If the fence inside prepare_wait() is not sequentially consistent, both sides
// can miss each other: the waiter parks although the predicate is already set
// and the notifier returns without waking anybody -> lost wakeup.
//
// Strategy: 1 waiter : 1 signaler pairs, each with its own notifier of size 1,
// a tight per-iteration rendezvous so both sequences fire simultaneously, and
// randomized nanosecond-scale jitter to sweep the window.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

constexpr int  ITERS      = 8000;                           // iterations / round / pair
constexpr int  MAX_ROUNDS = 1000000;
constexpr auto BUDGET     = std::chrono::milliseconds(10000);

std::atomic<uint64_t> g_round{0};
std::atomic<int>      g_round_done{0};
std::atomic<bool>     g_quit{false};
std::atomic<int>      g_soft{0};      // unexplained (recovered) multi-second stalls

inline void relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline uint32_t xs(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

// short, data-dependent delay (a few cycles per step); result is fed back into
// the RNG state so the compiler cannot remove it
inline uint32_t burn(uint32_t n, uint32_t x) {
  for (uint32_t i = 0; i < n; ++i) x = x * 1664525u + 1013904223u;
  return x;
}

struct alignas(128) Pair {
  tf::NonblockingNotifier*          nf{nullptr};
  alignas(128) std::atomic<unsigned> flag{0};   // the user predicate
  alignas(128) std::atomic<uint64_t> done{0};   // iterations completed by the waiter
  alignas(128) std::atomic<uint64_t> bar{0};    // two-thread rendezvous counter
  alignas(128) char                  pad{};
};

// two-thread sense-free barrier; both participants call it with the same
// monotonically increasing generation number
inline void bar_wait(std::atomic<uint64_t>& bar, uint64_t gen) {
  bar.fetch_add(1, std::memory_order_acq_rel);
  const uint64_t target = 2 * gen;
  for (int i = 0; bar.load(std::memory_order_acquire) < target; ++i) {
    if (i < 20000) relax();
    else           std::this_thread::yield();
  }
}

bool wait_round(uint64_t r) {
  for (int i = 0;; ++i) {
    if (g_round.load(std::memory_order_acquire) == r) return true;
    if (g_quit.load(std::memory_order_acquire))        return false;
    if (i < 4096) relax();
    else          std::this_thread::yield();
  }
}

// ---------------------------------------------------------------------------
// waiter: the only thread that ever waits on its notifier (wid == 0)
// ---------------------------------------------------------------------------
void waiter_fn(Pair* p, size_t idx) {

  uint32_t rs = 2654435761u * static_cast<uint32_t>(idx + 1) + 12345u;

  const size_t SCR = 1u << 14;                 // 128 KiB of store-buffer pressure
  std::vector<uint64_t> scr(SCR, 0);

  uint64_t gen = 0;

  for (uint64_t r = 1;; ++r) {

    if (!wait_round(r)) return;

    for (int it = 0; it < ITERS; ++it) {

      bar_wait(p->bar, ++gen);                 // fire together with the signaler

      uint32_t d = xs(rs) & 31u;
      if ((rs & 7u) == 0) d += (xs(rs) & 255u);
      rs = burn(d, rs);                        // jitter: sweep the window

      if (rs & 1u) {                           // delay visibility of the next RMW
        scr[(xs(rs) >> 5) & (SCR - 1)] = rs;
        scr[(xs(rs) >> 5) & (SCR - 1)] = rs;
      }

      // ---- the two-phase wait protocol, predicate read with relaxed loads ----
      p->nf->prepare_wait(0);
      for (;;) {
        if (p->flag.load(std::memory_order_relaxed)) { p->nf->cancel_wait(0); break; }
        p->nf->commit_wait(0);                           // park
        if (p->flag.load(std::memory_order_relaxed)) break;
        p->nf->prepare_wait(0);                          // woken early -> retry
      }

      p->flag.store(0, std::memory_order_relaxed);
      p->done.fetch_add(1, std::memory_order_release);
    }

    g_round_done.fetch_add(1, std::memory_order_release);
  }
}

// ---------------------------------------------------------------------------
// signaler: publishes the predicate and notifies; also the stall detector
// ---------------------------------------------------------------------------
void wait_consume(Pair* p, uint64_t expect, uint64_t round, int it) {

  auto progressed = [&] {
    return p->done.load(std::memory_order_acquire) >= expect;
  };

  for (int i = 0; i < 500; ++i) { if (progressed()) return; relax(); }

  auto dl = clk::now() + std::chrono::seconds(3);
  while (!progressed()) {
    if (clk::now() > dl) break;
    std::this_thread::yield();
  }
  if (progressed()) return;

  // --------- no progress for 3s: is the waiter a committed waiter? ----------
  bool parked = false;
  auto dl2 = clk::now() + std::chrono::milliseconds(500);
  while (clk::now() < dl2) {
    if (p->flag.load(std::memory_order_relaxed) == 1u && p->nf->num_waiters() >= 1) {
      parked = true;
      break;
    }
    if (progressed()) return;
    std::this_thread::yield();
  }

  if (parked) {
    // A correct notifier cannot leave a thread in the committed-waiter set once
    // the predicate was stored *before* notify(): either the waiter observes the
    // predicate, or notify() observes the (pre-)waiter and wakes it.
    p->nf->notify_all();                                   // rescue, for diagnosis
    bool rescued = false;
    auto dl3 = clk::now() + std::chrono::seconds(2);
    while (clk::now() < dl3) {
      if (progressed()) { rescued = true; break; }
      std::this_thread::yield();
    }
    std::fprintf(stderr,
                 "  round %llu iter %d: waiter parked while predicate==1; "
                 "extra notify_all %s\n",
                 static_cast<unsigned long long>(round), it,
                 rescued ? "released it" : "did NOT release it");
    fail("lost wakeup: thread stayed in the committed-waiter set although the "
         "predicate was published before notify()");
  }

  // ---- not observed parked: give it one more chance with an extra notify ----
  p->nf->notify_all();
  bool rescued = false;
  auto dl3 = clk::now() + std::chrono::seconds(3);
  while (clk::now() < dl3) {
    if (progressed()) { rescued = true; break; }
    std::this_thread::yield();
  }
  if (!rescued) {
    std::fprintf(stderr,
                 "  round %llu iter %d: flag=%u committed=%zu done=%llu expect=%llu\n",
                 static_cast<unsigned long long>(round), it,
                 p->flag.load(std::memory_order_relaxed), p->nf->num_waiters(),
                 static_cast<unsigned long long>(p->done.load()),
                 static_cast<unsigned long long>(expect));
    fail("deadlock: the posted token was never consumed, even after an extra notify_all()");
  }

  std::fprintf(stderr, "  [warn] round %llu iter %d: >3s stall, recovered only "
                       "after an extra notify_all()\n",
               static_cast<unsigned long long>(round), it);
  if (g_soft.fetch_add(1, std::memory_order_relaxed) + 1 >= 4) {
    fail("repeated lost-wakeup-like stalls: progress resumed only after extra notify_all()");
  }
}

void signaler_fn(Pair* p, size_t idx) {

  uint32_t rs = 0x9e3779b9u * static_cast<uint32_t>(idx + 7) + 777u;
  uint64_t gen = 0, expect = 0;

  for (uint64_t r = 1;; ++r) {

    if (!wait_round(r)) return;

    for (int it = 0; it < ITERS; ++it) {

      bar_wait(p->bar, ++gen);                 // fire together with the waiter

      uint32_t d = xs(rs) & 63u;
      if ((rs & 7u) == 0) d += (xs(rs) & 255u);
      rs = burn(d, rs);                        // jitter: sweep the window

      ++expect;
      p->flag.store(1, std::memory_order_relaxed);   // predicate first ...
      if ((it & 7) == 7) p->nf->notify_all();        // ... then notify
      else               p->nf->notify_one();

      wait_consume(p, expect, r, it);
    }

    g_round_done.fetch_add(1, std::memory_order_release);
  }
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;

  const size_t pairs = static_cast<size_t>(std::max(1u, std::min(6u, hc / 2u)));
  const int    need  = static_cast<int>(2 * pairs);

  std::vector<Pair*> ps;
  ps.reserve(pairs);
  for (size_t i = 0; i < pairs; ++i) {
    Pair* p = new Pair();
    p->nf   = new tf::NonblockingNotifier(1);  // intentionally leaked
    ps.push_back(p);
  }

  std::vector<std::thread> ts;
  ts.reserve(2 * pairs);
  for (size_t i = 0; i < pairs; ++i) {
    ts.emplace_back(waiter_fn,   ps[i], i);
    ts.emplace_back(signaler_fn, ps[i], i);
  }

  const auto start = clk::now();
  int round = 0;

  for (round = 1; round <= MAX_ROUNDS; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    g_round_done.store(0, std::memory_order_relaxed);
    g_round.store(static_cast<uint64_t>(round), std::memory_order_release);

    auto dl = clk::now() + std::chrono::seconds(9);
    while (g_round_done.load(std::memory_order_acquire) < need) {
      if (clk::now() > dl) {
        for (size_t i = 0; i < pairs; ++i) {
          std::fprintf(stderr, "  pair %zu: flag=%u committed=%zu done=%llu\n", i,
                       ps[i]->flag.load(std::memory_order_relaxed),
                       ps[i]->nf->num_waiters(),
                       static_cast<unsigned long long>(ps[i]->done.load()));
        }
        fail("round never completed: a waiter is stuck (lost wakeup / deadlock)");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    if (clk::now() - start > BUDGET) break;
  }

  g_quit.store(true, std::memory_order_release);
  for (auto& t : ts) t.join();

  std::fprintf(stderr, "no bug found after %d rounds (%d pairs x %d iters)\n",
               std::min(round, MAX_ROUNDS), static_cast<int>(pairs), ITERS);
  return 0;
}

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
// Stress test for lost wakeups in tf::NonblockingNotifier
// ---------------------------------------------------------------------------

#include <cstdint>
#include <algorithm>

namespace {

using clk = std::chrono::steady_clock;

inline void cpu_relax() {
#if defined(__i386__) || defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed | 1ull) {}
  uint64_t operator()() {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
  }
};

struct Ctx {
  tf::NonblockingNotifier notifier;
  alignas(64) std::atomic<long long>          tokens{0};      // the predicate
  alignas(64) std::atomic<long long>          consumed{0};
  alignas(64) std::atomic<int>                posts_left{0};
  alignas(64) std::atomic<unsigned long long> round{0};
  alignas(64) std::atomic<unsigned>           mode{0};
  alignas(64) std::atomic<int>                done{0};
  alignas(64) std::atomic<int>                stop_producers{0};
  alignas(64) std::atomic<int>                exited{0};
  explicit Ctx(size_t n) : notifier(n) {}
};

// take one token if available (predicate access is sequentially consistent)
inline bool try_take(Ctx& ctx) {
  long long t = ctx.tokens.load(std::memory_order_seq_cst);
  while(t > 0) {
    if(ctx.tokens.compare_exchange_weak(t, t - 1,
         std::memory_order_seq_cst, std::memory_order_seq_cst)) {
      return true;
    }
  }
  return false;
}

// claim up to `want` posts from the current round's budget
inline int claim(Ctx& ctx, int want) {
  int n = ctx.posts_left.load(std::memory_order_relaxed);
  for(;;) {
    if(n <= 0) return 0;
    int k = (want < n) ? want : n;
    if(ctx.posts_left.compare_exchange_weak(n, n - k, std::memory_order_relaxed)) {
      return k;
    }
  }
}

// randomized delay that straddles the workers' spin budget so that the
// notification lands sometimes while a worker spins, sometimes while it sits
// in the pre-wait stage, and sometimes while it is fully parked.
inline void producer_delay(Rng& rng) {
  uint64_t r = rng();
  switch(r & 15u) {
    case 0:
      std::this_thread::sleep_for(std::chrono::microseconds(20 + (int)((r >> 4) % 80)));
      break;
    case 1:
    case 2:
      std::this_thread::yield();
      break;
    default: {
      unsigned n = (unsigned)((r >> 4) & 0x3FFu);
      for(unsigned i = 0; i < n; ++i) cpu_relax();
      break;
    }
  }
}

void worker_main(Ctx& ctx, size_t wid, uint64_t seed) {
  Rng rng(seed);
  for(;;) {

    if(try_take(ctx)) {
      ctx.consumed.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    if(ctx.done.load(std::memory_order_seq_cst)) break;

    // bounded, randomized spin before entering the wait protocol
    unsigned spins = (unsigned)(rng() & 0x1FFu);
    bool saw = false;
    for(unsigned i = 0; i < spins; ++i) {
      if(ctx.tokens.load(std::memory_order_relaxed) > 0) { saw = true; break; }
      cpu_relax();
    }
    if(saw) continue;

    // ---- two-phase wait ----
    ctx.notifier.prepare_wait(wid);

    // occasionally widen the pre-wait window (this is exactly the race window)
    uint64_t r = rng();
    if((r & 7u) == 0) {
      unsigned n = (unsigned)((r >> 3) & 0x7Fu);
      for(unsigned i = 0; i < n; ++i) cpu_relax();
    }

    if(try_take(ctx)) {
      ctx.notifier.cancel_wait(wid);
      ctx.consumed.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    if(ctx.done.load(std::memory_order_seq_cst)) {
      ctx.notifier.cancel_wait(wid);
      break;
    }
    ctx.notifier.commit_wait(wid);   // park until notified
  }
  ctx.exited.fetch_add(1, std::memory_order_release);
}

void producer_main(Ctx& ctx, uint64_t seed) {
  Rng rng(seed);
  unsigned long long seen = 0;
  for(;;) {
    unsigned long long r = ctx.round.load(std::memory_order_acquire);
    if(r == seen) {
      if(ctx.stop_producers.load(std::memory_order_acquire)) return;
      std::this_thread::yield();
      continue;
    }
    seen = r;
    unsigned m = ctx.mode.load(std::memory_order_relaxed);
    for(;;) {
      int want = (m >= 2) ? (int)(1 + (rng() & 3u)) : 1;
      int k = claim(ctx, want);
      if(k == 0) break;
      producer_delay(rng);
      // publish predicate, then notify: exactly one wakeup per token
      ctx.tokens.fetch_add(k, std::memory_order_seq_cst);
      if(m == 3) {
        ctx.notifier.notify_all();
      }
      else if(m == 2) {
        ctx.notifier.notify_n((size_t)k);
      }
      else {
        for(int i = 0; i < k; ++i) ctx.notifier.notify_one();
      }
    }
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;

  // oversubscribe: preemption inside prepare_wait -> commit_wait widens the race
  size_t T = (size_t)hw * 2;
  if(T < 4)  T = 4;
  if(T > 16) T = 16;
  const size_t P = 2;           // concurrent notifiers
  const int    B = 512;         // tokens (and wakeups) per round

  const auto STRESS   = std::chrono::seconds(12);
  const auto STALL    = std::chrono::seconds(4);   // no-progress => lost wakeup
  const auto ROUNDCAP = std::chrono::seconds(8);
  const auto SHUTCAP  = std::chrono::seconds(3);

  Ctx ctx(T);

  std::vector<std::thread> workers, producers;
  workers.reserve(T);
  producers.reserve(P);
  for(size_t i = 0; i < T; ++i) {
    workers.emplace_back(worker_main, std::ref(ctx), i, 0x1234567ull * (i + 7) + 11);
  }
  for(size_t i = 0; i < P; ++i) {
    producers.emplace_back(producer_main, std::ref(ctx), 0x9E3779B9ull * (i + 3) + 101);
  }

  const auto t0 = clk::now();
  long long expected = 0;
  unsigned long long round = 0;

  while(clk::now() - t0 < STRESS) {

    ++round;
    std::fprintf(stderr, "ROUND %llu\n", round);

    ctx.mode.store((unsigned)(round & 3u), std::memory_order_relaxed);
    ctx.posts_left.store(B, std::memory_order_relaxed);
    expected += B;
    ctx.round.store(round, std::memory_order_release);   // release the round

    // wait for the round to drain; a single lost wakeup with all workers
    // parked freezes progress permanently.
    const auto rstart      = clk::now();
    auto       last_change = rstart;
    long long  last        = ctx.consumed.load(std::memory_order_seq_cst);

    for(;;) {
      long long c = ctx.consumed.load(std::memory_order_seq_cst);
      if(c > expected) {
        fail("consumed more tokens than were posted (token accounting broken)");
      }
      if(c >= expected) break;

      auto now = clk::now();
      if(c != last) { last = c; last_change = now; }

      if(now - last_change > STALL) {
        if(ctx.consumed.load(std::memory_order_seq_cst) >= expected) break;
        fail("lost wakeup: no consumer made progress for 4s while tokens were "
             "pending and every wakeup had already been issued");
      }
      if(now - rstart > ROUNDCAP) {
        if(ctx.consumed.load(std::memory_order_seq_cst) >= expected) break;
        fail("lost wakeup: round failed to drain within 8s");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    if(ctx.tokens.load(std::memory_order_seq_cst) != 0) {
      fail("tokens remain after the round drained (token accounting broken)");
    }
  }

  // ---- shutdown: every parked worker must be wakeable ----
  ctx.done.store(1, std::memory_order_seq_cst);
  const auto sd = clk::now();
  while(ctx.exited.load(std::memory_order_acquire) < (int)T) {
    ctx.notifier.notify_all();
    if(clk::now() - sd > SHUTCAP) {
      fail("lost wakeup: workers stayed parked despite repeated notify_all()");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(500));
  }

  ctx.stop_producers.store(1, std::memory_order_release);
  for(auto& t : producers) t.join();
  for(auto& t : workers)   t.join();

  if(ctx.notifier.num_waiters() != 0) {
    fail("notifier still reports committed waiters after all workers exited");
  }
  if(ctx.consumed.load() != expected || ctx.tokens.load() != 0) {
    fail("final token accounting mismatch");
  }

  std::fprintf(stderr, "completed %llu rounds, %lld tokens\n", round, expected);
  return 0;
}

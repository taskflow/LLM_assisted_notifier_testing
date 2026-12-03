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
// helpers
// ---------------------------------------------------------------------------

#include <cstdint>
#include <algorithm>

using clk = std::chrono::steady_clock;

static inline void cpu_pause() {
#if defined(__i386__) || defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static inline void spin_pause(unsigned n) {
  while(n--) cpu_pause();
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
  uint64_t next() {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return s;
  }
};

struct Ctx {
  alignas(64) std::atomic<int>      items{0};      // the wait predicate
  alignas(64) std::atomic<uint64_t> consumed{0};   // progress counter
  alignas(64) std::atomic<int>      stop{0};
  alignas(64) std::atomic<int>      finished{0};
};

// ---------------------------------------------------------------------------
// worker: canonical two-phase wait protocol
// ---------------------------------------------------------------------------
static void worker_main(tf::NonblockingNotifier* n, Ctx* c, size_t wid, uint64_t seed) {

  Rng rng(seed);

  for(;;) {

    // ---- try to claim one item (fast path) ----
    bool got = false;
    int v = c->items.load(std::memory_order_relaxed);
    while(v > 0) {
      if(c->items.compare_exchange_weak(v, v - 1,
                                        std::memory_order_acq_rel,
                                        std::memory_order_relaxed)) {
        got = true;
        break;
      }
    }

    if(got) {
      c->consumed.fetch_add(1, std::memory_order_release);
      // jitter: sweeps the phase at which we re-enter the wait protocol
      uint64_t r = rng.next();
      spin_pause((r & 3) ? unsigned(r % 64) : 0u);
      continue;
    }

    if(c->stop.load(std::memory_order_acquire)) {
      break;
    }

    // ---- two-phase wait ----
    n->prepare_wait(wid);
    if(c->items.load(std::memory_order_relaxed) > 0 ||
       c->stop.load(std::memory_order_relaxed)) {
      n->cancel_wait(wid);
      continue;
    }
    n->commit_wait(wid);   // must be released by the producer's notify
  }

  c->finished.fetch_add(1, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// handshake wait with stall detection
// ---------------------------------------------------------------------------
static void wait_for_consumption(tf::NonblockingNotifier& n, Ctx& ctx, uint64_t expected) {

  const auto t0 = clk::now();
  unsigned spins = 0;

  while(ctx.consumed.load(std::memory_order_acquire) < expected) {

    ++spins;
    if(spins < 512)       { cpu_pause();                 continue; }
    if(spins < 4096)      { std::this_thread::yield();   continue; }

    std::this_thread::sleep_for(std::chrono::microseconds(100));

    if(clk::now() - t0 <= std::chrono::milliseconds(2500)) {
      continue;
    }

    // ------------------------------------------------------------------
    // No progress for 2.5s although an item is pending and a notification
    // matching it has already been issued.  Try to rescue the sleeper: if
    // an extra notify_all() unblocks it, a wakeup was demonstrably lost.
    // ------------------------------------------------------------------
    n.notify_all();
    const auto r0 = clk::now();
    while(ctx.consumed.load(std::memory_order_acquire) < expected) {
      if(clk::now() - r0 > std::chrono::milliseconds(750)) break;
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if(ctx.consumed.load(std::memory_order_acquire) >= expected) {
      fail("lost wakeup: worker stayed parked with pending work; an extra notify_all() released it");
    }

    for(int k = 0; k < 200; ++k) {
      n.notify_all();
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      if(ctx.consumed.load(std::memory_order_acquire) >= expected) {
        fail("lost wakeup: worker stayed parked with pending work; repeated notify_all() released it");
      }
    }
    fail("deadlock: no consumption for >3s with pending work, even after repeated notify_all()");
  }
}

// ---------------------------------------------------------------------------
// one round
// ---------------------------------------------------------------------------
static void run_round(unsigned round, unsigned hw, clk::time_point global_deadline) {

  // waiter counts: tiny counts keep the race window tight and the park/unpark
  // latency low; >1 also exercises the lock-free waiter stack.
  static const unsigned pat[8] = {1, 2, 2, 3, 4, 2, 6, 3};
  unsigned cap = hw ? std::min(hw, 6u) : 4u;
  if(cap < 1u) cap = 1u;
  const size_t W = std::max(1u, std::min(pat[round % 8], cap));

  const unsigned mode = round % 4;                  // notify variant
  const unsigned jmax = 1u << (round % 8);          // jitter sweep: 1..128

  tf::NonblockingNotifier notifier(W);
  Ctx ctx;

  std::vector<std::thread> ths;
  ths.reserve(W);
  for(size_t i = 0; i < W; ++i) {
    ths.emplace_back(worker_main, &notifier, &ctx, i,
                     0x243f6a8885a308d3ull ^ (uint64_t(round) << 32) ^ (i * 0x9e3779b1ull));
  }

  Rng rng(0xbb67ae8584caa73bull ^ (uint64_t(round) * 0x100000001b3ull));
  uint64_t expected = 0;

  const auto round_end = std::min(clk::now() + std::chrono::milliseconds(25), global_deadline);

  for(unsigned iter = 0; iter < 4000; ++iter) {

    if((iter & 63) == 0 && clk::now() >= round_end) break;

    // phase jitter before publishing
    uint64_t r = rng.next();
    spin_pause((r & 3) ? unsigned(r % jmax) : 0u);

    const int batch = (mode == 3) ? 2 : 1;

    // publish predicate, then notify (mandatory order)
    ctx.items.fetch_add(batch, std::memory_order_release);
    expected += unsigned(batch);

    switch(mode) {
      case 0:  notifier.notify_one();  break;
      case 1:  notifier.notify_all();  break;
      case 2:  notifier.notify_n(1);   break;
      default: notifier.notify_n(2);   break;
    }

    // exactly `batch` items outstanding and `batch` wakeups issued:
    // a correct notifier must always complete this handshake
    wait_for_consumption(notifier, ctx, expected);
  }

  // ---- shutdown ----
  ctx.stop.store(1, std::memory_order_release);
  const auto s0 = clk::now();
  while(ctx.finished.load(std::memory_order_acquire) < int(W)) {
    notifier.notify_all();
    std::this_thread::sleep_for(std::chrono::microseconds(200));
    if(clk::now() - s0 > std::chrono::seconds(3)) {
      fail("shutdown stalled: worker not released by repeated notify_all() (lost wakeup)");
    }
  }
  for(auto& t : ths) t.join();

  // ---- post-round invariants ----
  if(ctx.consumed.load(std::memory_order_relaxed) != expected) {
    fail("post-round: consumed != produced");
  }
  if(ctx.items.load(std::memory_order_relaxed) != 0) {
    fail("post-round: items left unconsumed");
  }
  if(notifier.num_waiters() != 0) {
    fail("post-round: num_waiters() != 0 after every worker exited");
  }
  // ~NonblockingNotifier() additionally asserts the state word is clean here.
}

// ---------------------------------------------------------------------------
int main() {

  unsigned hw = std::thread::hardware_concurrency();

  const auto t_start = clk::now();
  const auto global_deadline = t_start + std::chrono::milliseconds(14000);

  for(unsigned round = 0; ; ++round) {

    if(clk::now() >= global_deadline) break;

    std::fprintf(stderr, "ROUND %u\n", round);

    run_round(round, hw, global_deadline);
  }

  return 0;
}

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

using clk = std::chrono::steady_clock;

static clk::time_point g_start;

static double elapsed_s() {
  return std::chrono::duration<double>(clk::now() - g_start).count();
}

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static inline void spin_for(unsigned n) {
  for (unsigned i = 0; i < n; ++i) cpu_relax();
}

static inline uint64_t xs(uint64_t& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

// ---------------------------------------------------------------------------
// Phase 1: a waiter that is never notified must actually park.
// Detects implementations where commit_wait falls through (and leaks the
// pre-wait ticket) instead of blocking.
// ---------------------------------------------------------------------------
static void park_check() {

  constexpr long   kBailout   = 100;    // returns w/o notify that mean "broken"
  constexpr int    kMaxIter   = 10000;  // keep pre-waiter field far from 2^16

  tf::NonblockingNotifier nb(4);

  std::atomic<long> returns{0};         // commit_wait returns before any notify
  std::atomic<bool> stop{false};
  std::atomic<bool> tdone{false};

  std::thread t([&]{
    for (int i = 0; i < kMaxIter; ++i) {
      if (stop.load(std::memory_order_seq_cst)) break;
      nb.prepare_wait(0);
      if (stop.load(std::memory_order_seq_cst)) {   // predicate re-check
        nb.cancel_wait(0);
        break;
      }
      nb.commit_wait(0);                            // must block until notified
      if (returns.fetch_add(1, std::memory_order_seq_cst) + 1 >= kBailout) break;
      if (stop.load(std::memory_order_seq_cst)) break;
    }
    tdone.store(true, std::memory_order_release);
  });

  // Wait until the waiter is parked (correct) or has spun out (broken).
  auto t0 = clk::now();
  for (;;) {
    if (returns.load(std::memory_order_seq_cst) >= kBailout) break;
    if (nb.num_waiters() >= 1) break;               // parked -> good
    if (clk::now() - t0 > std::chrono::milliseconds(300)) break;
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }

  const long c = returns.load(std::memory_order_seq_cst);

  // Release the waiter (notify_all also clears any pre-wait ticket).
  stop.store(true, std::memory_order_seq_cst);
  auto t1 = clk::now();
  while (!tdone.load(std::memory_order_acquire)) {
    nb.notify_all();
    std::this_thread::sleep_for(std::chrono::microseconds(200));
    if (clk::now() - t1 > std::chrono::seconds(2)) {
      std::fprintf(stderr, "  parked=%zu returns=%ld\n", nb.num_waiters(),
                   returns.load());
      fail("waiter could not be released by repeated notify_all (lost wakeup)");
    }
  }
  t.join();

  // NOTE: fail() before nb leaves scope, so we report our reason rather than
  // tripping the notifier's own destructor assertion.
  if (c >= kBailout) {
    std::fprintf(stderr, "  commit_wait returned %ld times with zero notifies\n", c);
    fail("commit_wait did not park: it returns although nobody notified "
         "(broken epoch/ticket check -> pre-wait tickets leak, wakeups lost)");
  }
  if (nb.num_waiters() != 0) {
    fail("waiter still reported as parked after it exited");
  }
}

// ---------------------------------------------------------------------------
// Phase 2: oversubscribed producer/consumer stress on the notifier.
// Each produced item is published (seq_cst) and followed by exactly one
// notify_one(); a correct notifier therefore never lets every waiter sleep
// while items remain.
// ---------------------------------------------------------------------------
static void stress_round(int round, unsigned W, unsigned P) {

  tf::NonblockingNotifier nb(W);

  std::atomic<int>      tasks{0};
  std::atomic<long>     consumed{0};
  std::atomic<bool>     done{false};
  std::atomic<unsigned> exited{0};
  std::atomic<bool>     go{false};

  const long items_per_prod = 128 + (round % 4) * 64;
  const long total          = static_cast<long>(P) * items_per_prod;
  const int  mode           = round % 4;

  std::vector<std::thread> th;
  th.reserve(W + P);

  // ---- waiters ----
  for (unsigned w = 0; w < W; ++w) {
    th.emplace_back([&, w]{
      while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
      for (;;) {
        // fast path: try to grab one item
        int t = tasks.load(std::memory_order_acquire);
        bool got = false;
        while (t > 0) {
          if (tasks.compare_exchange_weak(t, t - 1,
                                          std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
            got = true;
            break;
          }
        }
        if (got) {
          consumed.fetch_add(1, std::memory_order_acq_rel);
          continue;
        }
        if (done.load(std::memory_order_acquire)) break;

        // two-phase wait
        nb.prepare_wait(w);
        if (tasks.load(std::memory_order_seq_cst) > 0 ||
            done.load(std::memory_order_seq_cst)) {
          nb.cancel_wait(w);
          continue;
        }
        nb.commit_wait(w);
      }
      exited.fetch_add(1, std::memory_order_release);
    });
  }

  // ---- producers ----
  for (unsigned p = 0; p < P; ++p) {
    th.emplace_back([&, p]{
      uint64_t rng = 0x9E3779B97F4A7C15ull *
                     (static_cast<uint64_t>(round) * 1315423911u + p + 1);
      xs(rng);
      while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
      for (long i = 0; i < items_per_prod; ++i) {
        switch (mode) {
          case 0:                                       // burst: no delay
            break;
          case 1:                                       // very short jitter
            spin_for(static_cast<unsigned>(xs(rng) & 63u));
            break;
          case 2:                                       // broad jitter (~0-4us)
            spin_for(static_cast<unsigned>(xs(rng) & 4095u));
            break;
          default:                                      // let waiters park
            std::this_thread::yield();
            spin_for(static_cast<unsigned>(xs(rng) & 1023u));
            break;
        }
        tasks.fetch_add(1, std::memory_order_seq_cst);  // publish predicate
        nb.notify_one();                                // then notify
      }
    });
  }

  go.store(true, std::memory_order_release);

  // ---- wait for all items to be consumed ----
  auto round_t0 = clk::now();
  auto prog_t0  = round_t0;
  long last     = 0;
  for (;;) {
    long c = consumed.load(std::memory_order_acquire);
    if (c >= total) break;
    if (c != last) { last = c; prog_t0 = clk::now(); }
    auto now = clk::now();
    if (now - prog_t0 > std::chrono::seconds(2) ||
        now - round_t0 > std::chrono::seconds(5)) {
      std::fprintf(stderr,
        "  stalled: consumed=%ld/%ld pending=%d parked=%zu waiters=%u\n",
        c, total, tasks.load(), nb.num_waiters(), W);
      done.store(true, std::memory_order_seq_cst);
      nb.notify_all();
      fail("lost wakeup: published items stayed unconsumed while waiters slept");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }

  // ---- shutdown ----
  done.store(true, std::memory_order_seq_cst);
  auto t1 = clk::now();
  while (exited.load(std::memory_order_acquire) < W) {
    nb.notify_all();
    std::this_thread::sleep_for(std::chrono::microseconds(300));
    if (clk::now() - t1 > std::chrono::seconds(2)) {
      std::fprintf(stderr, "  shutdown: exited=%u/%u parked=%zu\n",
                   exited.load(), W, nb.num_waiters());
      fail("lost wakeup at shutdown: waiters stayed parked across many notify_all");
    }
  }
  for (auto& x : th) x.join();

  if (tasks.load(std::memory_order_seq_cst) != 0) {
    fail("task counter not drained at end of round");
  }
  if (consumed.load(std::memory_order_seq_cst) != total) {
    fail("consumed count mismatch at end of round");
  }
  if (nb.num_waiters() != 0) {
    fail("a waiter is still parked although every thread has exited");
  }
}

// ---------------------------------------------------------------------------
int main() {

  g_start = clk::now();

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;

  unsigned W = 2 * hc;            // deliberate oversubscription
  if (W < 4)  W = 4;
  if (W > 16) W = 16;

  unsigned P = hc / 2;
  if (P < 2) P = 2;
  if (P > 4) P = 4;

  std::fprintf(stderr, "config: waiters=%u producers=%u hw=%u\n", W, P, hc);

  int round = 0;
  while (elapsed_s() < 14.0 && round < 500000) {
    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);
    park_check();
    stress_round(round, W, P);
  }

  std::fprintf(stderr, "no bug found after %d rounds (%.1fs)\n",
               round, elapsed_s());
  return 0;
}

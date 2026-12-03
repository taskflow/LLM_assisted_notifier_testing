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
#include <cstdarg>

using clk = std::chrono::steady_clock;

static clk::time_point g_start;

static double elapsed_s() {
  return std::chrono::duration<double>(clk::now() - g_start).count();
}

static char g_msg[512];

[[noreturn]] static void failf(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(g_msg, sizeof(g_msg), fmt, ap);
  va_end(ap);
  fail(g_msg);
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

static inline void nap_us(long us) {
  std::this_thread::sleep_for(std::chrono::microseconds(us));
}

// Notifiers are heap allocated and deliberately leaked when we bail out, so a
// detached worker thread sitting inside commit_wait() cannot touch dead memory
// while std::exit() runs.

// ---------------------------------------------------------------------------
// Phase A: one thread, one notifier, ZERO notifications.
//
// A correct commit_wait() MUST park here: its ticket is the only one, so the
// epoch difference is exactly 0 ("my turn") and the waiter has to push itself
// onto the stack and block.  Therefore:
//   * ANY return from commit_wait() (even a single one) is a bug, and
//   * never parking (spinning forever) is a bug as well.
// This is deterministic, no race window has to be hit.
// ---------------------------------------------------------------------------
static void lone_park_check(int round) {

  tf::NonblockingNotifier* nb = new tf::NonblockingNotifier(4);

  std::atomic<int> st{0};              // 0: not started, 1: before commit, 2: returned

  std::thread t([&]{
    nb->prepare_wait(0);
    st.store(1, std::memory_order_seq_cst);
    nb->commit_wait(0);                // must block: nobody ever notifies
    st.store(2, std::memory_order_seq_cst);
  });

  bool parked = false;
  auto t0 = clk::now();
  while (clk::now() - t0 < std::chrono::milliseconds(1500)) {
    if (st.load(std::memory_order_seq_cst) == 2) break;     // broken: fell through
    if (nb->num_waiters() >= 1) { parked = true; break; }   // correct: parked
    nap_us(50);
  }

  if (st.load(std::memory_order_seq_cst) == 2) {
    t.detach();
    failf("round %d: commit_wait() returned although nobody ever notified "
          "(wrong epoch/ticket comparison: the waiter falls through instead of "
          "parking and leaks its pre-wait ticket)", round);
  }
  if (!parked) {
    t.detach();
    failf("round %d: commit_wait() neither parked nor returned within 1.5s "
          "(waiter is stuck spinning in the epoch loop - leaked pre-wait ticket)",
          round);
  }

  // Exactly one notify_one() must release the single parked waiter.
  nb->notify_one();
  t0 = clk::now();
  while (st.load(std::memory_order_seq_cst) != 2) {
    if (clk::now() - t0 > std::chrono::milliseconds(2000)) {
      t.detach();
      failf("round %d: a single notify_one() did not wake the only parked waiter "
            "(lost wakeup)", round);
    }
    nap_us(50);
  }
  t.join();

  if (nb->num_waiters() != 0) {
    failf("round %d: notifier still reports a parked waiter after it returned", round);
  }
  delete nb;                           // destructor asserts a clean state
}

// ---------------------------------------------------------------------------
// Phase B: N waiters all park (ticket order must resolve), then verify that
// notify_one() wakes exactly one and notify_n(2) wakes exactly two.
// ---------------------------------------------------------------------------
static void group_park_check(int round, unsigned N) {

  tf::NonblockingNotifier* nb = new tf::NonblockingNotifier(N);

  std::atomic<unsigned> ret{0};
  std::vector<std::thread> th;
  th.reserve(N);

  for (unsigned i = 0; i < N; ++i) {
    th.emplace_back([&, i]{
      nb->prepare_wait(i);
      nb->commit_wait(i);
      ret.fetch_add(1, std::memory_order_seq_cst);
    });
  }

  auto detach_all = [&]{ for (auto& x : th) x.detach(); };

  auto t0 = clk::now();
  for (;;) {
    unsigned r = ret.load(std::memory_order_seq_cst);
    if (r != 0) {
      detach_all();
      failf("round %d: %u of %u commit_wait() calls returned although nobody "
            "notified (waiters are not parking)", round, r, N);
    }
    size_t p = nb->num_waiters();
    if (p == N) break;
    if (clk::now() - t0 > std::chrono::milliseconds(2000)) {
      detach_all();
      failf("round %d: only %zu of %u waiters parked within 2s", round, p, N);
    }
    nap_us(50);
  }

  // --- notify_one() must wake exactly one ---
  nb->notify_one();
  t0 = clk::now();
  while (ret.load(std::memory_order_seq_cst) == 0) {
    if (clk::now() - t0 > std::chrono::milliseconds(2000)) {
      detach_all();
      failf("round %d: notify_one() woke none of the %u parked waiters", round, N);
    }
    nap_us(50);
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  if (ret.load(std::memory_order_seq_cst) != 1) {
    unsigned r = ret.load(std::memory_order_seq_cst);
    detach_all();
    failf("round %d: a single notify_one() released %u waiters (expected 1)", round, r);
  }

  // --- notify_n(2) must wake exactly two more (N >= 4 keeps it < notify_all) ---
  if (N >= 4) {
    nb->notify_n(2);
    t0 = clk::now();
    while (ret.load(std::memory_order_seq_cst) < 3) {
      if (clk::now() - t0 > std::chrono::milliseconds(2000)) {
        unsigned r = ret.load(std::memory_order_seq_cst);
        detach_all();
        failf("round %d: notify_n(2) released only %u waiters in total (expected 3)",
              round, r);
      }
      nap_us(50);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    unsigned r = ret.load(std::memory_order_seq_cst);
    if (r != 3) {
      detach_all();
      failf("round %d: notify_one()+notify_n(2) released %u waiters (expected 3)",
            round, r);
    }
  }

  // --- release the rest ---
  t0 = clk::now();
  while (ret.load(std::memory_order_seq_cst) < N) {
    nb->notify_all();
    nap_us(200);
    if (clk::now() - t0 > std::chrono::milliseconds(2000)) {
      unsigned r = ret.load(std::memory_order_seq_cst);
      detach_all();
      failf("round %d: only %u of %u waiters woke across repeated notify_all() "
            "(lost wakeup)", round, r, N);
    }
  }
  for (auto& x : th) x.join();

  if (nb->num_waiters() != 0) {
    failf("round %d: waiters still reported as parked after all threads returned", round);
  }
  delete nb;
}

// ---------------------------------------------------------------------------
// Probe: after a notifier has quiesced (all users joined) its internal state
// must be clean.  If pre-wait tickets leaked, a single notify_one() is absorbed
// by the phantom pre-waiters and the freshly parked probe is never woken.
// ---------------------------------------------------------------------------
static void probe_clean(tf::NonblockingNotifier* nb, int round, const char* ctx) {

  std::atomic<int> st{0};
  std::thread t([&]{
    nb->prepare_wait(0);
    nb->commit_wait(0);
    st.store(2, std::memory_order_seq_cst);
  });

  bool parked = false;
  auto t0 = clk::now();
  while (clk::now() - t0 < std::chrono::milliseconds(1500)) {
    if (st.load(std::memory_order_seq_cst) == 2) break;
    if (nb->num_waiters() >= 1) { parked = true; break; }
    nap_us(50);
  }
  if (st.load(std::memory_order_seq_cst) == 2) {
    t.detach();
    failf("round %d (%s): probe commit_wait() returned with no notify pending "
          "(stale epoch credit / waiter does not park)", round, ctx);
  }
  if (!parked) {
    t.detach();
    failf("round %d (%s): probe commit_wait() did not park within 1.5s", round, ctx);
  }

  nb->notify_one();
  t0 = clk::now();
  while (st.load(std::memory_order_seq_cst) != 2) {
    if (clk::now() - t0 > std::chrono::milliseconds(2000)) {
      t.detach();
      failf("round %d (%s): one notify_one() failed to wake the only parked waiter "
            "-> pre-wait tickets leaked into the notifier state", round, ctx);
    }
    nap_us(50);
  }
  t.join();
}

// ---------------------------------------------------------------------------
// Phase C: oversubscribed producer/consumer stress (lost-wakeup hunting).
// ---------------------------------------------------------------------------
static void stress_round(int round, unsigned W, unsigned P) {

  tf::NonblockingNotifier* nb = new tf::NonblockingNotifier(W);

  std::atomic<int>      tasks{0};
  std::atomic<long>     consumed{0};
  std::atomic<bool>     done{false};
  std::atomic<unsigned> exited{0};
  std::atomic<bool>     go{false};

  const long items_per_prod = 96 + (round % 4) * 48;
  const long total          = static_cast<long>(P) * items_per_prod;
  const int  mode           = round % 4;

  std::vector<std::thread> th;
  th.reserve(W + P);

  auto detach_all = [&]{ for (auto& x : th) x.detach(); };

  // ---- waiters ----
  for (unsigned w = 0; w < W; ++w) {
    th.emplace_back([&, w]{
      while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
      for (;;) {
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

        nb->prepare_wait(w);
        if (tasks.load(std::memory_order_seq_cst) > 0 ||
            done.load(std::memory_order_seq_cst)) {
          nb->cancel_wait(w);
          continue;
        }
        nb->commit_wait(w);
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
          case 0: break;                                             // burst
          case 1: spin_for(static_cast<unsigned>(xs(rng) & 63u));     // tiny jitter
                  break;
          case 2: spin_for(static_cast<unsigned>(xs(rng) & 4095u));   // broad jitter
                  break;
          default: std::this_thread::yield();                         // let them park
                  spin_for(static_cast<unsigned>(xs(rng) & 1023u));
                  break;
        }
        tasks.fetch_add(1, std::memory_order_seq_cst);   // publish predicate
        if ((xs(rng) & 7u) == 0) nb->notify_n(1);        // equivalent to notify_one
        else                     nb->notify_one();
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
        now - round_t0 > std::chrono::seconds(4)) {
      std::fprintf(stderr,
        "  stalled: consumed=%ld/%ld pending=%d parked=%zu waiters=%u\n",
        c, total, tasks.load(), nb->num_waiters(), W);
      detach_all();
      failf("round %d: lost wakeup - published items stayed unconsumed while "
            "waiters slept", round);
    }
    nap_us(200);
  }

  // ---- shutdown ----
  done.store(true, std::memory_order_seq_cst);
  auto t1 = clk::now();
  while (exited.load(std::memory_order_acquire) < W) {
    nb->notify_all();
    nap_us(300);
    if (clk::now() - t1 > std::chrono::seconds(2)) {
      std::fprintf(stderr, "  shutdown: exited=%u/%u parked=%zu\n",
                   exited.load(), W, nb->num_waiters());
      detach_all();
      failf("round %d: lost wakeup at shutdown - waiters stayed parked across "
            "many notify_all()", round);
    }
  }
  for (auto& x : th) x.join();

  if (tasks.load(std::memory_order_seq_cst) != 0) {
    failf("round %d: task counter not drained at end of round", round);
  }
  if (consumed.load(std::memory_order_seq_cst) != total) {
    failf("round %d: consumed count mismatch at end of round", round);
  }
  if (nb->num_waiters() != 0) {
    failf("round %d: a waiter is still parked although every thread has exited", round);
  }

  // internal state must be pristine again
  probe_clean(nb, round, "post-stress");

  delete nb;                           // destructor asserts a clean state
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

  unsigned G = (W < 8) ? W : 8;   // group-park size

  std::fprintf(stderr, "config: waiters=%u producers=%u group=%u hw=%u\n", W, P, G, hc);

  int round = 0;
  while (elapsed_s() < 12.0 && round < 500000) {
    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);
    lone_park_check(round);         // deterministic: must park, must not fall through
    group_park_check(round, G);     // parking order + exact wakeup counts
    stress_round(round, W, P);      // lost-wakeup hunting + state-hygiene probe
  }

  std::fprintf(stderr, "no bug found after %d rounds (%.1fs)\n",
               round, elapsed_s());
  return 0;
}

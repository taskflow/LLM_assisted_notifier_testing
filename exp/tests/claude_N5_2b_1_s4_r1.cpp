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
// Event-count stress test: the notify races the *pre-wait window*.
//
//   consumer:  if (items) consume;
//              prepare_wait(wid);           <-- pre-waiter ticket taken
//              <random micro delay>         <-- widen the vulnerable window
//              if (items) cancel_wait(wid); else commit_wait(wid);
//
//   producer:  items += b;  notify_one()/notify_n(b)/notify_all();
//
// Several producers notify concurrently with several consumers entering /
// leaving the protocol, so notifications land on pre-waiters, on stacked
// waiters, and on both at once.  A lost wakeup manifests as: items pending,
// consumers parked, zero progress -- detected with hard deadlines.
// ---------------------------------------------------------------------------

#include <mutex>
#include <condition_variable>
#include <cstdarg>
#include <algorithm>
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

constexpr std::chrono::milliseconds HARD_WAIT{6000};   // per-wait deadline
constexpr std::chrono::milliseconds BUDGET{12000};     // rounds time budget
constexpr int MAX_ROUNDS = 1000000;

[[noreturn]] void failf(const char* fmt, ...) {
  static char buf[1024];
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  fail(buf);
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed | 1ull) {}
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  uint32_t bounded(uint32_t n) { return n ? static_cast<uint32_t>(next() % n) : 0u; }
};

inline void spin_cycles(uint32_t n) {
  for (volatile uint32_t i = 0; i < n; ++i) { }
}

tf::NonblockingNotifier* g_nf = nullptr;

std::atomic<long long> g_items{0};       // the wait predicate
std::atomic<long long> g_consumed{0};
std::atomic<int>       g_round{0};
std::atomic<bool>      g_quit{false};
std::atomic<int>       g_prod_done{0};
std::atomic<int>       g_alive{0};
std::atomic<int>       g_ipp{0};         // items per producer this round
std::atomic<int>       g_mode{0};

std::mutex              g_m;             // only used for the producer round gate
std::condition_variable g_cv;

// ---------------------------------------------------------------------------
void consumer(size_t wid) {

  Rng rng(0x1234567u + static_cast<uint64_t>(wid) * 0x9E3779B9ull);

  while (!g_quit.load(std::memory_order_acquire)) {

    // --- try to consume one item (predicate test + act) --------------------
    long long v = g_items.load(std::memory_order_acquire);
    bool got = false;
    while (v > 0) {
      if (g_items.compare_exchange_weak(v, v - 1,
                                        std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
        got = true;
        break;
      }
    }
    if (got) {
      g_consumed.fetch_add(1, std::memory_order_acq_rel);
      continue;
    }

    // jitter before entering the protocol
    spin_cycles(rng.bounded(24));

    // --- two-phase wait ----------------------------------------------------
    g_nf->prepare_wait(wid);

    // widen the pre-wait window so notifications can land right here
    spin_cycles(rng.bounded(48));

    if (g_items.load(std::memory_order_seq_cst) > 0 ||
        g_quit.load(std::memory_order_seq_cst)) {
      g_nf->cancel_wait(wid);
      continue;
    }

    g_nf->commit_wait(wid);
  }

  g_alive.fetch_sub(1, std::memory_order_acq_rel);
}

// ---------------------------------------------------------------------------
void producer(int pid, size_t nconsumers) {

  Rng rng(0xA5A5A5A5u + static_cast<uint64_t>(pid) * 0xBF58476D1CE4E5B9ull);
  int myround = 0;

  for (;;) {
    {
      std::unique_lock<std::mutex> lk(g_m);
      g_cv.wait(lk, [&] {
        return g_quit.load(std::memory_order_relaxed) ||
               g_round.load(std::memory_order_relaxed) > myround;
      });
      if (g_quit.load(std::memory_order_relaxed)) {
        return;
      }
      myround = g_round.load(std::memory_order_relaxed);
    }

    const int cnt  = g_ipp.load(std::memory_order_relaxed);
    const int mode = g_mode.load(std::memory_order_relaxed);

    // desynchronize the producers
    spin_cycles(rng.bounded(256));

    int produced = 0;
    while (produced < cnt) {

      int burst = 1;
      if (mode == 1)      burst = 1 + static_cast<int>(rng.bounded(3));
      else if (mode == 2) burst = 1 + static_cast<int>(rng.bounded(5));
      else if (mode == 3) burst = 1 + static_cast<int>(rng.bounded(2));
      if (burst > cnt - produced) burst = cnt - produced;

      // publish the predicate, then notify (notify_* starts with a seq_cst fence)
      g_items.fetch_add(burst, std::memory_order_seq_cst);

      switch (mode) {
        case 0:
          for (int i = 0; i < burst; ++i) g_nf->notify_one();
          break;
        case 1:
          g_nf->notify_n(static_cast<size_t>(burst));
          break;
        case 2:
          if (rng.bounded(2)) g_nf->notify_all();
          else                g_nf->notify_n(nconsumers);
          break;
        default:
          if (rng.bounded(2)) { for (int i = 0; i < burst; ++i) g_nf->notify_one(); }
          else                g_nf->notify_n(static_cast<size_t>(burst));
          break;
      }

      produced += burst;

      // jitter: sometimes let consumers fully park, sometimes hammer
      const uint32_t j = rng.bounded(96);
      if (j == 0)      std::this_thread::yield();
      else if (j < 48) spin_cycles(j * 12);
    }

    g_prod_done.fetch_add(1, std::memory_order_release);
  }
}

// bounded wait; never hangs
template <typename DoneF>
bool wait_until(DoneF done, std::chrono::milliseconds limit) {
  const auto deadline = clk::now() + limit;
  int spins = 0;
  while (!done()) {
    if (++spins < 256) std::this_thread::yield();
    else               std::this_thread::sleep_for(std::chrono::microseconds(100));
    if (clk::now() >= deadline) return done();
  }
  return true;
}

} // namespace

// ---------------------------------------------------------------------------
int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;

  const size_t N = static_cast<size_t>(std::min(16u, std::max(4u, hw)));          // consumers
  const int    P = static_cast<int>(std::min(4u, std::max(2u, hw / 4u)));         // producers

  tf::NonblockingNotifier nf(N);
  g_nf = &nf;
  g_alive.store(static_cast<int>(N), std::memory_order_relaxed);

  std::vector<std::thread> cons, prod;
  cons.reserve(N);
  prod.reserve(static_cast<size_t>(P));
  for (size_t i = 0; i < N; ++i)            cons.emplace_back(consumer, i);
  for (int i = 0; i < P; ++i)               prod.emplace_back(producer, i, N);

  const auto start = clk::now();
  int completed = 0;

  for (int r = 1; r <= MAX_ROUNDS; ++r) {

    if (clk::now() - start > BUDGET) break;

    std::fprintf(stderr, "ROUND %d\n", r);

    const int       mode  = r % 4;
    const int       ipp   = 8 + static_cast<int>((static_cast<unsigned>(r) * 37u) % 120u);
    const long long total = static_cast<long long>(ipp) * P;

    // all consumers are parked here (verified at the end of the previous round),
    // so resetting the counters is race-free
    g_items.store(0, std::memory_order_relaxed);
    g_consumed.store(0, std::memory_order_relaxed);
    g_prod_done.store(0, std::memory_order_relaxed);
    g_ipp.store(ipp, std::memory_order_relaxed);
    g_mode.store(mode, std::memory_order_relaxed);

    {
      std::lock_guard<std::mutex> lk(g_m);
      g_round.store(r, std::memory_order_relaxed);
    }
    g_cv.notify_all();

    // ---- (1) all items produced ------------------------------------------
    if (!wait_until([&] { return g_prod_done.load(std::memory_order_acquire) == P; },
                    HARD_WAIT)) {
      failf("round %d (mode %d): only %d of %d producers finished within %lld ms "
            "(consumed %lld of %lld, %lld pending, num_waiters=%zu) - a notify_* "
            "call appears to be stuck",
            r, mode, g_prod_done.load(), P, (long long)HARD_WAIT.count(),
            g_consumed.load(), total, g_items.load(), nf.num_waiters());
    }

    // ---- (2) every produced item must eventually be consumed -------------
    if (!wait_until([&] { return g_consumed.load(std::memory_order_acquire) >= total; },
                    HARD_WAIT)) {
      const long long c0   = g_consumed.load(std::memory_order_acquire);
      const long long left = g_items.load(std::memory_order_acquire);
      const size_t    park = nf.num_waiters();
      // rescue probe: if an extra notify_all() unblocks things, the earlier
      // notifications were lost while work was already published.
      nf.notify_all();
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      const long long c1 = g_consumed.load(std::memory_order_acquire);
      failf("round %d (mode %d): LOST WAKEUP - %lld of %lld produced items consumed, "
            "%lld item(s) pending while %zu of %zu consumers were parked; a rescue "
            "notify_all() then released %lld more item(s)",
            r, mode, c0, total, left, park, N, c1 - c0);
    }

    const long long consumed = g_consumed.load(std::memory_order_acquire);
    if (consumed != total) {
      failf("round %d (mode %d): %lld items consumed but only %lld were produced",
            r, mode, consumed, total);
    }
    if (g_items.load(std::memory_order_acquire) != 0) {
      failf("round %d (mode %d): %lld item(s) left over after full consumption",
            r, mode, g_items.load());
    }
    if (nf.num_waiters() > N) {
      failf("round %d (mode %d): num_waiters()=%zu exceeds the %zu existing threads",
            r, mode, nf.num_waiters(), N);
    }

    // ---- (3) quiescence: with no work left every consumer must re-park ----
    if (!wait_until([&] { return nf.num_waiters() == N; }, HARD_WAIT)) {
      failf("round %d (mode %d): with no work left, only %zu of %zu consumers "
            "returned to the committed-waiter state within %lld ms - a thread is "
            "stuck inside the wait protocol or a waiter was dropped",
            r, mode, nf.num_waiters(), N, (long long)HARD_WAIT.count());
    }

    completed = r;
  }

  // ---- shutdown ----------------------------------------------------------
  {
    std::lock_guard<std::mutex> lk(g_m);
    g_quit.store(true, std::memory_order_seq_cst);
  }
  g_cv.notify_all();

  const auto t0 = clk::now();
  while (g_alive.load(std::memory_order_acquire) > 0 &&
         clk::now() - t0 < std::chrono::seconds(3)) {
    nf.notify_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (g_alive.load(std::memory_order_acquire) > 0) {
    failf("shutdown: %d consumer(s) stayed parked despite repeated notify_all() "
          "after the quit flag was published (lost wakeup)",
          g_alive.load(std::memory_order_acquire));
  }

  for (auto& t : cons) t.join();
  for (auto& t : prod) t.join();

  std::fprintf(stderr,
    "OK: %d rounds completed with %zu consumers / %d producers, "
    "no lost wakeup detected\n", completed, N, P);
  return 0;
}

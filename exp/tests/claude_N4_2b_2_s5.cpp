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
// Test below
// ---------------------------------------------------------------------------
#include <algorithm>
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

inline void spin_pause(uint32_t n) {
  for (uint32_t i = 0; i < n; ++i) cpu_relax();
}

// tiny deterministic PRNG (per thread)
struct LCG {
  uint64_t s;
  explicit LCG(uint64_t seed) : s(seed * 6364136223846793005ull + 1442695040888963407ull) {}
  uint32_t next() {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<uint32_t>(s >> 33);
  }
};

struct Shared {
  explicit Shared(size_t n) : notifier(n) {}
  tf::NonblockingNotifier      notifier;
  alignas(64) std::atomic<int>  items{0};      // the wait predicate
  alignas(64) std::atomic<long> consumed{0};
  alignas(64) std::atomic<int>  stop{0};
  alignas(64) std::atomic<int>  producers_done{0};
  alignas(64) std::atomic<int>  consumers_done{0};
};

bool try_consume(Shared& S) {
  int v = S.items.load(std::memory_order_seq_cst);
  while (v > 0) {
    if (S.items.compare_exchange_weak(v, v - 1,
                                      std::memory_order_seq_cst,
                                      std::memory_order_seq_cst)) {
      S.consumed.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
  }
  return false;
}

// Waiter following exactly the documented two-phase protocol. The bounded spin
// between the re-check and commit_wait() is legal and widens the window in
// which a notification is delivered to this thread while it is a *pre-waiter*.
void consumer_fn(Shared* S, size_t wid, uint32_t spinmax, uint64_t seed) {
  LCG rng(seed);
  for (;;) {
    if (S->stop.load(std::memory_order_seq_cst)) break;
    if (try_consume(*S)) continue;

    S->notifier.prepare_wait(wid);

    // re-check the predicate
    if (S->items.load(std::memory_order_seq_cst) > 0 ||
        S->stop.load(std::memory_order_seq_cst)) {
      S->notifier.cancel_wait(wid);
      continue;
    }

    // stress window: a notify_* landing here consumes this thread's pre-wait
    // ticket, so the following commit_wait() must return immediately.
    if (spinmax) spin_pause(rng.next() % (spinmax + 1));

    S->notifier.commit_wait(wid);
  }
  S->consumers_done.fetch_add(1, std::memory_order_release);
}

void producer_fn(Shared* S, int n, uint32_t delaymax, uint64_t seed) {
  LCG rng(seed);
  for (int i = 0; i < n; ++i) {
    S->items.fetch_add(1, std::memory_order_seq_cst);   // set predicate first
    uint32_t r = rng.next() % 100;
    if      (r < 85) S->notifier.notify_one();
    else if (r < 97) S->notifier.notify_n(2);
    else             S->notifier.notify_all();
    if (delaymax) spin_pause(rng.next() % (delaymax + 1));
  }
  S->producers_done.fetch_add(1, std::memory_order_release);
}

template <typename T, typename U>
bool wait_ge(std::atomic<T>& a, U target, double secs) {
  const T tgt = static_cast<T>(target);
  auto deadline = clk::now() +
      std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(secs));
  for (;;) {
    if (a.load(std::memory_order_acquire) >= tgt) return true;
    if (clk::now() >= deadline) return a.load(std::memory_order_acquire) >= tgt;
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

} // namespace

int main() {

  const auto t_start = clk::now();
  auto elapsed = [&] {
    return std::chrono::duration<double>(clk::now() - t_start).count();
  };

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  const size_t hw_c = std::min<size_t>(std::max<size_t>(hw, 2), 8);

  // rotating configurations; round 1 is the most sensitive one
  const size_t   cons_tab [] = {2, 1, 4, hw_c, 3, 2, 8, 1};
  const size_t   prod_tab [] = {2, 1, 3, 2,    1, 4, 2, 2};
  const uint32_t spin_tab [] = {512, 128, 1024, 32, 2048, 0, 64, 256};
  const uint32_t delay_tab[] = {512, 64, 1024, 128, 0, 256, 32, 768};

  const double START_DEADLINE = 14.0;  // no new round may start after this
  const double T_PROD  = 2.0;
  const double T_CONS  = 2.0;
  const double T_DRAIN = 2.0;

  for (long round = 1; round <= 1000000; ++round) {

    if (elapsed() >= START_DEADLINE) break;

    std::fprintf(stderr, "ROUND %ld\n", round);
    std::fflush(stderr);

    const size_t   ncons    = cons_tab [(round - 1) % 8];
    const size_t   nprod    = prod_tab [(round - 1) % 8];
    const uint32_t spinmax  = spin_tab [(round - 1) % 8];
    const uint32_t delaymax = delay_tab[((round - 1) / 8) % 8];
    const int      per_prod = (delaymax >= 512) ? 128 : 256;
    const long     total    = static_cast<long>(nprod) * per_prod;

    // Deliberately leaked: if we bail out with fail() while a thread is stuck
    // inside commit_wait(), that thread must keep seeing valid memory, and the
    // notifier's destructor assertion must not turn a detection into a crash.
    Shared* S = new Shared(ncons);

    std::vector<std::thread> cs, ps;
    cs.reserve(ncons);
    ps.reserve(nprod);
    for (size_t i = 0; i < ncons; ++i) {
      cs.emplace_back(consumer_fn, S, i, spinmax,
                      0x9E3779B97F4A7C15ull * (uint64_t)(round * 64 + i + 1));
    }
    for (size_t i = 0; i < nprod; ++i) {
      ps.emplace_back(producer_fn, S, per_prod, delaymax,
                      0x85EBCA6B12345677ull * (uint64_t)(round * 64 + i + 33));
    }

    // ---- phase 1: producers must terminate --------------------------------
    if (!wait_ge(S->producers_done, (int)nprod, T_PROD)) {
      fail("producer thread never finished: notify_*() livelocked");
    }

    // ---- phase 2: genuine lost-wakeup check -------------------------------
    // Every produced item was published before a notification, so a correct
    // notifier guarantees all of them get consumed with no extra help.
    if (!wait_ge(S->consumed, total, T_CONS)) {
      fail("lost wakeup: produced items stayed unconsumed while consumers idled "
           "(a waiter never returned from commit_wait / never got unparked)");
    }

    // ---- phase 3: everybody must be wakeable ------------------------------
    S->stop.store(1, std::memory_order_seq_cst);
    bool drained = false;
    auto deadline = clk::now() +
        std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(T_DRAIN));
    while (clk::now() < deadline) {
      S->notifier.notify_all();
      if (S->consumers_done.load(std::memory_order_acquire) == (int)ncons) {
        drained = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if (!drained && S->consumers_done.load(std::memory_order_acquire) == (int)ncons) {
      drained = true;
    }
    if (!drained) {
      fail("waiter stuck: did not leave commit_wait() even after stop + repeated "
           "notify_all() (lost wakeup / epoch spin)");
    }

    // safe now: every thread published completion as its last action
    for (auto& t : ps) t.join();
    for (auto& t : cs) t.join();

    if (S->notifier.num_waiters() != 0) {
      fail("notifier still reports committed waiters after all waiters exited");
    }
    // S intentionally not deleted (see above)
  }

  return 0;
}

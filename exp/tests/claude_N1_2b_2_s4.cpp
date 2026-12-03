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

#include <cstdint>

namespace {

using Clock = std::chrono::steady_clock;

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  __asm__ __volatile__("" ::: "memory");
#endif
}

// One independent (producer, consumer, notifier) group. Exactly one waiter per
// notifier => every lost wakeup is immediately terminal and thus observable.
struct alignas(128) Group {
  Group() : nf(1) {}
  tf::NonblockingNotifier nf;
  std::atomic<int64_t> work{0};      // the user predicate: work > 0
  std::atomic<int64_t> consumed{0};
  char pad[64];
};

std::atomic<uint64_t> g_round{0};        // round ticket for producers
std::atomic<int64_t>  g_items{0};        // items per producer per round
std::atomic<unsigned> g_jitter{0};       // max jitter (in cpu_relax iterations)
std::atomic<bool>     g_stop{false};
std::atomic<int>      g_prod_exited{0};
std::atomic<int>      g_cons_exited{0};

void producer(Group* g, uint64_t seed) {
  uint64_t last = 0;
  uint64_t rng  = seed * 0x9E3779B97F4A7C15ull + 0x1234567ull;
  for (;;) {
    uint64_t r;
    while ((r = g_round.load(std::memory_order_acquire)) == last) {
      if (g_stop.load(std::memory_order_relaxed)) {
        g_prod_exited.fetch_add(1, std::memory_order_release);
        return;
      }
      std::this_thread::yield();
    }
    last = r;
    const int64_t  items = g_items.load(std::memory_order_relaxed);
    const unsigned jmax  = g_jitter.load(std::memory_order_relaxed);

    for (int64_t i = 0; i < items; ++i) {
      // Align our publication with the moment the consumer runs out of work
      // and heads towards prepare_wait(): wait until the previous item is gone.
      int spins = 0;
      while (g->work.load(std::memory_order_relaxed) != 0) {
        if (g_stop.load(std::memory_order_relaxed)) break;
        if (++spins >= 2048) { spins = 0; std::this_thread::yield(); }
        else                 { cpu_relax(); }
      }
      if (g_stop.load(std::memory_order_relaxed)) break;

      // sub-microsecond random offset: sweeps the tiny race window
      rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
      unsigned d = (unsigned)(rng % (uint64_t)(jmax + 1u));
      for (unsigned k = 0; k < d; ++k) cpu_relax();

      // publish predicate, then notify (notify_one() has the seq_cst fence)
      g->work.fetch_add(1, std::memory_order_relaxed);
      g->nf.notify_one();
    }
  }
}

void consumer(Group* g) {
  const size_t wid = 0;
  for (;;) {
    // try to take one item
    int64_t w = g->work.load(std::memory_order_relaxed);
    bool took = false;
    while (w > 0) {
      if (g->work.compare_exchange_weak(w, w - 1,
                                        std::memory_order_acquire,
                                        std::memory_order_relaxed)) {
        took = true;
        break;
      }
    }
    if (took) {
      g->consumed.fetch_add(1, std::memory_order_release);
      continue;
    }
    if (g_stop.load(std::memory_order_relaxed)) break;

    g->nf.prepare_wait(wid);
    // relaxed recheck: correct only if prepare_wait() carries a seq_cst fence
    if (g->work.load(std::memory_order_relaxed) > 0 ||
        g_stop.load(std::memory_order_relaxed)) {
      g->nf.cancel_wait(wid);
      continue;
    }
    g->nf.commit_wait(wid);
  }
  g_cons_exited.fetch_add(1, std::memory_order_release);
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;
  int G = (int)(hc / 2);
  if (G < 1) G = 1;
  if (G > 8) G = 8;

  // calibrate the cost of one cpu_relax() so the jitter table is in nanoseconds
  double ns_per_relax;
  {
    const int N = 200000;
    auto s = Clock::now();
    for (int i = 0; i < N; ++i) cpu_relax();
    auto e = Clock::now();
    ns_per_relax = std::chrono::duration<double, std::nano>(e - s).count() / N;
    if (ns_per_relax < 0.3) ns_per_relax = 0.3;
  }

  std::vector<Group*> groups;
  groups.reserve((size_t)G);
  for (int i = 0; i < G; ++i) groups.push_back(new Group());  // leaked on purpose

  const int64_t ITEMS = 5000;
  g_items.store(ITEMS, std::memory_order_relaxed);

  std::vector<std::thread> ths;
  ths.reserve((size_t)(2 * G));
  for (int i = 0; i < G; ++i) ths.emplace_back(consumer, groups[i]);
  for (int i = 0; i < G; ++i) ths.emplace_back(producer, groups[i], (uint64_t)(i + 1));

  // jitter sweep, expressed in nanoseconds
  const double jns[] = {0, 5, 10, 15, 20, 30, 40, 55, 75, 100,
                        140, 200, 280, 400, 600, 900, 1300, 1800, 2500, 60};
  const int NJ = (int)(sizeof(jns) / sizeof(jns[0]));

  const auto t0 = Clock::now();
  const auto start_budget = std::chrono::milliseconds(17000);
  const auto hard_budget  = std::chrono::milliseconds(22000);

  auto total_consumed = [&]() {
    int64_t t = 0;
    for (auto g : groups) t += g->consumed.load(std::memory_order_acquire);
    return t;
  };

  int  round = 0;
  bool out_of_time = false;

  while (!out_of_time && (Clock::now() - t0) < start_budget) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    for (auto g : groups) g->consumed.store(0, std::memory_order_relaxed);

    unsigned jcnt = (unsigned)(jns[(round - 1) % NJ] / ns_per_relax);
    if (jcnt > 100000u) jcnt = 100000u;
    g_jitter.store(jcnt, std::memory_order_relaxed);

    const int64_t target = ITEMS * (int64_t)G;
    g_round.fetch_add(1, std::memory_order_release);

    int64_t last = -1;
    auto last_prog = Clock::now();

    for (;;) {
      int64_t tot = total_consumed();
      if (tot >= target) break;

      auto now = Clock::now();
      if (tot != last) { last = tot; last_prog = now; }

      if (now - t0 > hard_budget) { out_of_time = true; break; }

      if (now - last_prog >= std::chrono::milliseconds(1200)) {

        // ---- suspicious: no progress at all for 1.2 s --------------------
        const int64_t base = tot;
        bool moved = false;

        // (1) confirm it is not merely a slow/overloaded machine
        for (int k = 0; k < 100 && !moved; ++k) {
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
          if (total_consumed() > base) moved = true;
        }

        if (!moved) {
          // smoking gun: a committed waiter sleeping although work is pending
          bool parked_with_work = false;
          for (auto g : groups) {
            if (g->work.load(std::memory_order_relaxed) > 0 &&
                g->nf.num_waiters() > 0) {
              parked_with_work = true;
            }
          }
          // (2) rescue: if a wakeup was lost, notify_all() revives everything
          for (int k = 0; k < 200 && !moved; ++k) {
            for (auto g : groups) g->nf.notify_all();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            if (total_consumed() > base) moved = true;
          }
          if (moved) {
            std::fprintf(stderr,
              "round %d: stalled at %lld/%lld, revived by rescue notify_all "
              "(parked-with-work observed = %d)\n",
              round, (long long)base, (long long)target, (int)parked_with_work);
            fail("lost wakeup: waiter stayed parked although the predicate was "
                 "published before notify_one(); only a rescue notify_all() "
                 "restarted progress");
          }
          fail("deadlock: no progress even after repeated rescue notify_all()");
        }

        last = -1;
        last_prog = Clock::now();
      }

      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }

  // ---- shutdown -----------------------------------------------------------
  g_stop.store(true, std::memory_order_release);
  for (int k = 0; k < 800; ++k) {
    for (auto g : groups) g->nf.notify_all();
    if (g_cons_exited.load(std::memory_order_acquire) == G &&
        g_prod_exited.load(std::memory_order_acquire) == G) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  if (g_cons_exited.load(std::memory_order_acquire) == G &&
      g_prod_exited.load(std::memory_order_acquire) == G) {
    for (auto& t : ths) t.join();
    std::fprintf(stderr, "no lost wakeup observed in %d rounds\n", round);
    std::fflush(stderr);
    return 0;
  }

  // threads still asleep somewhere; do not hang the harness
  for (auto& t : ths) t.detach();
  std::fprintf(stderr, "no lost wakeup observed in %d rounds (forced exit)\n", round);
  std::fflush(stderr);
  std::_Exit(0);
}

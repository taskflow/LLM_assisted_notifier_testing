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

#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

constexpr int    MAX_W     = 6;
constexpr int    MAX_P     = 3;
constexpr double BUDGET    = 16.0;   // seconds of normal-run wall clock
constexpr int    RUN_MS    = 50;     // hammering time per round

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint32_t operator()() {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return static_cast<uint32_t>(s >> 32);
  }
};

// a few nanoseconds of delay; used to sweep the relative phase of the two
// threads through the whole prepare_wait/commit_wait window
inline void spin(uint32_t n) {
  static thread_local volatile uint32_t sink = 0;
  for (uint32_t i = 0; i < n; ++i) sink = sink + 1u;
}

struct alignas(64) Slot { std::atomic<int> v{0}; };

struct Shared {
  tf::NonblockingNotifier* nf = nullptr;
  int      W = 1, P = 1, mode = 0;
  unsigned seed = 1;
  Slot     slot[MAX_P];                              // the user predicate
  alignas(64) std::atomic<long long> produced{0};
  alignas(64) std::atomic<long long> consumed{0};
  alignas(64) std::atomic<int> stop{0};
  alignas(64) std::atomic<int> prod_done{0};
  alignas(64) std::atomic<int> waiters_exited{0};
  alignas(64) std::atomic<int> prods_exited{0};
};

// Predicate evaluation + consumption.  The first probe is a *plain relaxed
// load*: no RMW, so the waiter side adds no extra barrier beyond the one the
// notifier itself installs in prepare_wait().
inline bool take(Shared* sh, int start) {
  const int P = sh->P;
  for (int k = 0; k < P; ++k) {
    int p = start + k;
    if (p >= P) p -= P;
    if (sh->slot[p].v.load(std::memory_order_relaxed) != 0 &&
        sh->slot[p].v.exchange(0, std::memory_order_acq_rel) == 1) {
      sh->consumed.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
  }
  return false;
}

void waiter_fn(Shared* sh, int wid) {

  const size_t id = static_cast<size_t>(wid);
  Rng rng(0x5DEECE66Dull ^ (uint64_t(sh->seed) * 2654435761u) ^ uint64_t(wid * 40503 + 7));
  const int start = (sh->P > 0) ? (wid % sh->P) : 0;

  for (;;) {

    if (sh->stop.load(std::memory_order_acquire)) break;

    if (take(sh, start)) {                 // predicate true -> act
      continue;
    }

    const uint32_t r = rng();

    // occasional pure prepare/cancel churn: concurrent pre-wait tickets that
    // interleave with the notifications of the other threads
    if ((r & 15u) == 0u) {
      sh->nf->prepare_wait(id);
      spin((r >> 28) & 7u);
      sh->nf->cancel_wait(id);
      continue;                            // predicate is re-checked at the top
    }

    sh->nf->prepare_wait(id);              // ---- enter the window ----

    // sweep the window width: usually a couple of nanoseconds, sometimes wide
    if ((r & 0x3Fu) == 0u) spin(((r >> 16) & 1023u) + 16u);
    else                   spin((r >> 4) & 7u);

    if (sh->stop.load(std::memory_order_acquire) || take(sh, start)) {
      sh->nf->cancel_wait(id);
      continue;
    }

    if ((r >> 8) & 1u) spin((r >> 9) & 3u); // jitter right before committing

    sh->nf->commit_wait(id);               // ---- may park ----
  }

  sh->waiters_exited.fetch_add(1, std::memory_order_release);
}

void producer_fn(Shared* sh, int pid) {

  Rng rng(0x2545F4914F6CDD1Dull ^ (uint64_t(sh->seed) * 97u) ^ uint64_t(pid * 7919 + 13));
  std::atomic<int>& slot = sh->slot[pid].v;

  for (;;) {

    if (sh->prod_done.load(std::memory_order_acquire) ||
        sh->stop.load(std::memory_order_acquire)) {
      break;
    }

    // wait until our previous token has been consumed; a lost wake-up
    // therefore stalls this producer instead of being papered over
    uint32_t guard = 0;
    bool quit = false;
    while (slot.load(std::memory_order_acquire) != 0) {
      if (sh->prod_done.load(std::memory_order_acquire) ||
          sh->stop.load(std::memory_order_acquire)) { quit = true; break; }
      if ((++guard & 0x1FFu) == 0u) std::this_thread::yield();
    }
    if (quit) break;

    const uint32_t r = rng();
    spin(r & 31u);                          // random phase vs. the waiters

    sh->produced.fetch_add(1, std::memory_order_relaxed);

    // THE predicate store: plain release store, exactly as documented.  The
    // only StoreLoad barrier before the notifier reads its state is the
    // seq_cst fence inside notify_*().
    slot.store(1, std::memory_order_release);

    switch (sh->mode) {
      case 0:  sh->nf->notify_one(); break;
      case 1:  if (((r >> 20) & 7u) == 0u) sh->nf->notify_all();
               else                        sh->nf->notify_one();
               break;
      default: sh->nf->notify_all(); break;
    }
  }

  sh->prods_exited.fetch_add(1, std::memory_order_release);
}

} // namespace

int main() {

  const auto t0 = clk::now();
  long long total_tokens = 0;

  // configurations: lots of 1x1 ping-pong (any lost wake-up is instantly
  // fatal there) mixed with multi-waiter rounds that fill the waiter stack
  static const struct { int W, P; } cfgs[] = {
    {1,1},{1,1},{2,1},{1,1},{3,1},{1,1},{2,2},{1,1},
    {4,1},{2,1},{1,2},{5,1},{1,1},{6,3},{3,2},{4,2}
  };
  const int NCFG = static_cast<int>(sizeof(cfgs) / sizeof(cfgs[0]));

  for (int round = 1; ; ++round) {

    if (std::chrono::duration<double>(clk::now() - t0).count() > BUDGET) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    const int W    = cfgs[(round - 1) % NCFG].W;
    const int P    = cfgs[(round - 1) % NCFG].P;
    const int mode = ((round - 1) / NCFG) % 3;   // 0: one, 1: mixed, 2: all

    auto* nf = new tf::NonblockingNotifier(static_cast<size_t>(W));
    auto* sh = new Shared();
    sh->nf   = nf;
    sh->W    = W;
    sh->P    = P;
    sh->mode = mode;
    sh->seed = static_cast<unsigned>(round) * 2654435761u + 12345u;

    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(W + P));
    for (int i = 0; i < W; ++i) ths.emplace_back(waiter_fn,   sh, i);
    for (int i = 0; i < P; ++i) ths.emplace_back(producer_fn, sh, i);

    // ---- free-running hammering phase ----------------------------------
    std::this_thread::sleep_for(std::chrono::milliseconds(RUN_MS));

    // ---- stop producing, then everything must drain --------------------
    sh->prod_done.store(1, std::memory_order_release);

    auto dl = clk::now() + std::chrono::seconds(2);
    while (sh->prods_exited.load(std::memory_order_acquire) != P) {
      if (clk::now() > dl) {
        std::fprintf(stderr, "producer stuck: round=%d W=%d P=%d mode=%d "
                             "produced=%lld consumed=%lld waiters=%zu\n",
                     round, W, P, mode,
                     sh->produced.load(), sh->consumed.load(), nf->num_waiters());
        for (auto& t : ths) t.detach();
        fail("a producer never finished: its token was never consumed "
             "(lost wake-up blocked the pipeline)");
      }
      std::this_thread::yield();
    }

    const long long prod = sh->produced.load(std::memory_order_acquire);
    total_tokens += prod;

    dl = clk::now() + std::chrono::seconds(2);
    for (;;) {
      long long cons = sh->consumed.load(std::memory_order_acquire);
      if (cons == prod) break;
      if (cons > prod) {
        for (auto& t : ths) t.detach();
        fail("token accounting broken: more tokens consumed than produced");
      }
      if (clk::now() > dl) {
        // distinguish a lost wake-up (waiter parked although the predicate
        // was already visible) from a hard deadlock inside the protocol
        bool recovered = false;
        for (int k = 0; k < 400; ++k) {
          nf->notify_all();
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          if (sh->consumed.load(std::memory_order_acquire) == prod) {
            recovered = true;
            break;
          }
        }
        std::fprintf(stderr,
          "stuck: round=%d W=%d P=%d mode=%d produced=%lld consumed=%lld "
          "committed_waiters=%zu recovered=%d\n",
          round, W, P, mode, prod, sh->consumed.load(),
          nf->num_waiters(), (int)recovered);
        if (!recovered) {
          for (auto& t : ths) t.detach();
          fail("deadlock: a waiter never came back from the two-phase wait "
               "protocol even after repeated notify_all()");
        }
        for (auto& t : ths) t.detach();
        fail("lost wake-up: a waiter stayed parked although the predicate was "
             "published before the notification (prepare_wait/commit_wait "
             "window)");
      }
      std::this_thread::yield();
    }

    // ---- shut the waiters down -----------------------------------------
    sh->stop.store(1, std::memory_order_release);
    bool all_out = false;
    dl = clk::now() + std::chrono::seconds(3);
    while (clk::now() < dl) {
      nf->notify_all();
      if (sh->waiters_exited.load(std::memory_order_acquire) == W) {
        all_out = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if (!all_out) {
      std::fprintf(stderr, "shutdown stuck: round=%d W=%d P=%d mode=%d "
                           "exited=%d committed_waiters=%zu\n",
                   round, W, P, mode,
                   sh->waiters_exited.load(), nf->num_waiters());
      for (auto& t : ths) t.detach();
      fail("a parked waiter was never released by notify_all()");
    }

    for (auto& t : ths) t.join();

    if (sh->consumed.load(std::memory_order_relaxed) != prod) {
      fail("token accounting broken after shutdown");
    }
    if (nf->num_waiters() != 0) {
      fail("notifier still reports committed waiters after all waiters "
           "returned from the wait protocol");
    }

    delete sh;
    delete nf;   // exercises the notifier's internal state assertion
  }

  std::fprintf(stderr, "no bug found (tokens handed over: %lld)\n", total_tokens);
  return 0;
}

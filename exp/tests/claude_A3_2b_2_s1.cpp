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
// test below
// ---------------------------------------------------------------------------

#include <cstdint>
#include <algorithm>

using clk = std::chrono::steady_clock;

static clk::time_point g_t0;

static inline double secs_since_start() {
  return std::chrono::duration<double>(clk::now() - g_t0).count();
}

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static inline void spin_n(unsigned n) {
  for(unsigned i = 0; i < n; ++i) cpu_relax();
}

// time we stop *starting* new work (keeps the worst case < 25s)
static constexpr int    START_BUDGET_MS = 15000;
// how long we wait, without re-notifying, before declaring a lost wakeup
static const auto CONFIRM = std::chrono::seconds(3);

// ===========================================================================
// Phase A: tight rendezvous between one notifier and N waiters
// ===========================================================================

static constexpr uint64_t QUIT_ID = ~uint64_t(0);

struct RendezCtx {
  alignas(128) std::atomic<uint64_t> cur{0};      // current iteration id (QUIT_ID = exit)
  alignas(128) std::atomic<uint64_t> arrive{0};   // monotonic arrival counter
  alignas(128) std::atomic<uint64_t> acked{0};    // monotonic completion counter
  alignas(128) std::atomic<unsigned> pred{0};     // the user predicate
  alignas(128) std::atomic<int>      in_commit{0};// diagnostics only
  alignas(128) tf::AtomicNotifier    nf;
  int nc;
  explicit RendezCtx(int n) : nf(static_cast<size_t>(n)), nc(n) {}
};

// canonical waiter usage, exactly as documented in the header
static void rendez_consumer(RendezCtx* r, int tid) {
  for(uint64_t it = 1;; ++it) {
    for(;;) {
      uint64_t c = r->cur.load(std::memory_order_acquire);
      if(c == it)      break;
      if(c == QUIT_ID) return;
      cpu_relax();
    }

    // announce arrival: this is the alignment point for the notifier
    r->arrive.fetch_add(1, std::memory_order_release);

    while(r->pred.load(std::memory_order_relaxed) == 0) {
      r->nf.prepare_wait(static_cast<size_t>(tid));
      if(r->pred.load(std::memory_order_relaxed) != 0) {
        r->nf.cancel_wait(static_cast<size_t>(tid));
        break;
      }
      r->in_commit.fetch_add(1, std::memory_order_relaxed);
      r->nf.commit_wait(static_cast<size_t>(tid));
      r->in_commit.fetch_sub(1, std::memory_order_relaxed);
    }

    r->acked.fetch_add(1, std::memory_order_release);
  }
}

// mode 0: notify_all,  mode 1: nc x notify_one,  mode 2: notify_n(nc)
static void rendez_round(int round, int nc, int mode, uint64_t iters,
                         clk::time_point stop_starting) {
  RendezCtx r(nc);
  std::vector<std::thread> th;
  th.reserve(static_cast<size_t>(nc));
  for(int i = 0; i < nc; ++i) th.emplace_back(rendez_consumer, &r, i);

  for(uint64_t it = 1; it <= iters; ++it) {

    if(clk::now() >= stop_starting) break;

    const uint64_t target = it * static_cast<uint64_t>(nc);

    r.pred.store(0, std::memory_order_relaxed);
    r.cur.store(it, std::memory_order_release);          // release: pred==0 is visible

    // wait until every waiter is right at the door of prepare_wait
    while(r.arrive.load(std::memory_order_acquire) < target) cpu_relax();

    // sweep the offset at which the notify lands inside the race window
    const unsigned d = (it & 1u)
      ? static_cast<unsigned>(it % 24u)
      : static_cast<unsigned>((it * 7u + static_cast<unsigned>(round)) % 200u);
    spin_n(d);

    r.pred.store(1, std::memory_order_relaxed);          // predicate first ...
    switch(mode) {                                       // ... then notify
      case 0:  r.nf.notify_all(); break;
      case 1:  for(int k = 0; k < nc; ++k) r.nf.notify_one(); break;
      default: r.nf.notify_n(static_cast<size_t>(nc)); break;
    }

    // every waiter must now make progress; we never notify again here, so a
    // lost wakeup cannot be masked by the test itself.
    auto soft = clk::now() + std::chrono::milliseconds(50);
    while(r.acked.load(std::memory_order_acquire) < target) {
      if(clk::now() >= soft) {
        auto hard = clk::now() + CONFIRM;
        while(r.acked.load(std::memory_order_acquire) < target) {
          if(clk::now() >= hard) {
            std::fprintf(stderr,
              "  stall: round=%d iter=%llu nc=%d mode=%d acked=%llu/%llu "
              "in_commit=%d num_waiters=%zu pred=%u t=%.1fs\n",
              round, (unsigned long long)it, nc, mode,
              (unsigned long long)r.acked.load(),
              (unsigned long long)target,
              r.in_commit.load(), r.nf.num_waiters(),
              r.pred.load(), secs_since_start());
            fail("lost wakeup: waiter still blocked in commit_wait although the "
                 "predicate was stored before notify()");
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        break;  // just a slow machine; carry on
      }
      cpu_relax();
    }

    // all waiters completed -> the waiter count must be balanced again
    if(r.nf.num_waiters() != 0) {
      std::fprintf(stderr, "  round=%d iter=%llu num_waiters=%zu\n",
        round, (unsigned long long)it, r.nf.num_waiters());
      fail("waiter count not balanced after every waiter finished");
    }
  }

  r.cur.store(QUIT_ID, std::memory_order_release);
  for(auto& t : th) t.join();
}

// ===========================================================================
// Phase B: executor-shaped work queue (producers push + notify, workers drain)
// ===========================================================================

struct QueueCtx {
  alignas(128) std::atomic<int64_t>  q{0};
  alignas(128) std::atomic<uint64_t> consumed{0};
  alignas(128) std::atomic<int>      stop{0};
  alignas(128) std::atomic<int>      exited{0};
  alignas(128) tf::AtomicNotifier    nf;
  explicit QueueCtx(int n) : nf(static_cast<size_t>(n)) {}
};

static void queue_consumer(QueueCtx* c, int tid) {
  for(;;) {
    for(;;) {                                   // drain
      int64_t v = c->q.load(std::memory_order_relaxed);
      if(v <= 0) break;
      if(c->q.compare_exchange_weak(v, v - 1, std::memory_order_relaxed)) {
        c->consumed.fetch_add(1, std::memory_order_relaxed);
      }
    }
    if(c->stop.load(std::memory_order_relaxed)) break;

    c->nf.prepare_wait(static_cast<size_t>(tid));
    if(c->q.load(std::memory_order_relaxed) > 0 ||
       c->stop.load(std::memory_order_relaxed)) {
      c->nf.cancel_wait(static_cast<size_t>(tid));
      continue;
    }
    c->nf.commit_wait(static_cast<size_t>(tid));
  }
  c->exited.fetch_add(1, std::memory_order_release);
}

static void queue_producer(QueueCtx* c, int items, unsigned seed) {
  for(int i = 0; i < items; ++i) {
    spin_n((seed + static_cast<unsigned>(i) * 11u) % 64u);
    c->q.fetch_add(1, std::memory_order_relaxed);
    c->nf.notify_all();
  }
}

static void queue_round(int round, int np, int ncons, int items_each) {
  QueueCtx c(ncons);
  std::vector<std::thread> cons, prod;
  cons.reserve(static_cast<size_t>(ncons));
  prod.reserve(static_cast<size_t>(np));
  for(int i = 0; i < ncons; ++i) cons.emplace_back(queue_consumer, &c, i);
  for(int i = 0; i < np; ++i)
    prod.emplace_back(queue_producer, &c, items_each,
                      static_cast<unsigned>(i * 37 + round));
  for(auto& t : prod) t.join();

  const uint64_t total = static_cast<uint64_t>(np) * static_cast<uint64_t>(items_each);

  auto soft = clk::now() + std::chrono::milliseconds(200);
  while(c.consumed.load(std::memory_order_acquire) < total) {
    if(clk::now() >= soft) {
      auto hard = clk::now() + CONFIRM;
      while(c.consumed.load(std::memory_order_acquire) < total) {
        if(clk::now() >= hard) {
          std::fprintf(stderr,
            "  stall: round=%d consumed=%llu/%llu queued=%lld num_waiters=%zu t=%.1fs\n",
            round, (unsigned long long)c.consumed.load(),
            (unsigned long long)total, (long long)c.q.load(),
            c.nf.num_waiters(), secs_since_start());
          fail("lost wakeup: queued work left unconsumed while all workers sleep");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      break;
    }
    std::this_thread::yield();
  }

  // shutdown: repeated notify_all must always release the sleepers
  c.stop.store(1, std::memory_order_relaxed);
  auto sd = clk::now() + CONFIRM;
  while(c.exited.load(std::memory_order_acquire) < ncons) {
    c.nf.notify_all();
    if(clk::now() >= sd) {
      std::fprintf(stderr, "  round=%d exited=%d/%d num_waiters=%zu\n",
        round, c.exited.load(), ncons, c.nf.num_waiters());
      fail("worker never woke up despite repeated notify_all()");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  for(auto& t : cons) t.join();

  if(c.nf.num_waiters() != 0) fail("waiter count not balanced at end of queue round");
}

// ===========================================================================

int main() {
  g_t0 = clk::now();

  unsigned hcu = std::thread::hardware_concurrency();
  if(hcu < 2) hcu = 2;
  int nhw = static_cast<int>(std::min<unsigned>(hcu - 1u, 8u));
  if(nhw < 1) nhw = 1;

  const auto stop_starting = g_t0 + std::chrono::milliseconds(START_BUDGET_MS);

  struct Cfg { int kind; int nc; int mode; };  // kind 0 = rendezvous, 1 = queue
  static const Cfg cfgs[] = {
    {0,  1, 0},   // 1 waiter, notify_all      -- tightest alignment
    {0,  1, 1},   // 1 waiter, notify_one
    {0,  2, 0},   // 2 waiters, notify_all     -- WAITER_MASK early-out stress
    {0,  1, 2},   // 1 waiter, notify_n
    {0,  2, 1},   // 2 waiters, 2x notify_one
    {0, -1, 0},   // hw-1 waiters, notify_all  -- max contention on _state
    {1,  2, 0},   // work-queue round
    {0,  1, 0},
    {0,  3, 0},
    {1, -1, 0},   // work-queue round, hw-1 workers
  };
  const int ncfg = static_cast<int>(sizeof(cfgs) / sizeof(cfgs[0]));

  int round = 0;
  while(clk::now() < stop_starting) {
    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    const Cfg& cf = cfgs[(round - 1) % ncfg];
    int nc = (cf.nc < 0) ? nhw : cf.nc;
    if(nc < 1) nc = 1;

    if(cf.kind == 0) {
      rendez_round(round, nc, cf.mode, /*iters=*/1500, stop_starting);
    }
    else {
      queue_round(round, /*producers=*/2, nc, /*items_each=*/1200);
    }
  }

  std::fprintf(stderr, "no bug found after %d rounds (%.1fs)\n",
               round, secs_since_start());
  return 0;
}

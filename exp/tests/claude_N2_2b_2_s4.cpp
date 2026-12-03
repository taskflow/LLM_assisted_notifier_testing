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
// stress test for lost wakeups in tf::NonblockingNotifier
// ---------------------------------------------------------------------------

#include <cstdint>

using clk = std::chrono::steady_clock;

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static inline void spin(unsigned n) { while (n--) cpu_relax(); }

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  inline uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};

enum : int { M_ONE = 0, M_N = 1, M_ALL = 2 };

struct Cell {
  tf::NonblockingNotifier* nf = nullptr;
  std::atomic<int>*        work = nullptr;   // predicate(s): relaxed atomics only
  int  nwork = 1;
  int  nc = 1, np = 1, mode = M_ONE;
  bool per_target = false;
  const char* name = "";
  alignas(64) std::atomic<uint64_t> consumed{0};
  alignas(64) std::atomic<int>      prod_done{0};
  alignas(64) std::atomic<int>      exited{0};
  // main-thread-only bookkeeping
  uint64_t target = 0, last_seen = 0;
  clk::time_point last_change{}, stuck_since{};
  bool stuck = false;
};

static std::atomic<int>  g_round{0};
static std::atomic<bool> g_stop{false};
static const int         g_items = 12;      // items produced per producer per round

static inline void do_notify(Cell* c) {
  switch (c->mode) {
    case M_ONE: c->nf->notify_one(); break;
    case M_N:   c->nf->notify_n(2);  break;
    default:    c->nf->notify_all(); break;
  }
}

static void producer_fn(Cell* c, int pid) {
  Rng rng(0x51ED270Bull * (uint64_t)(pid + 1) ^ (uint64_t)(uintptr_t)c);
  int cur = 0;
  for (;;) {
    g_round.wait(cur, std::memory_order_acquire);
    cur = g_round.load(std::memory_order_acquire);
    if (g_stop.load(std::memory_order_acquire)) break;

    for (int i = 0; i < g_items; ++i) {
      uint64_t r = rng.next();
      if (((r >> 16) & 63u) == 0u) std::this_thread::yield();
      spin((unsigned)(r & 63u));                 // sweep the race phase
      int t = c->per_target ? (int)((r >> 32) % (uint64_t)c->nc) : 0;
      // predicate update, then notify back-to-back (keeps the window tight)
      c->work[t].fetch_add(1, std::memory_order_relaxed);
      do_notify(c);
    }
    c->prod_done.fetch_add(1, std::memory_order_release);
  }
  c->exited.fetch_add(1, std::memory_order_release);
}

static void consumer_fn(Cell* c, int wid) {
  Rng rng(0x9E3779B9ull * (uint64_t)(wid + 3) ^ ((uint64_t)(uintptr_t)c >> 3));
  std::atomic<int>* slot = &c->work[c->per_target ? wid : 0];
  for (;;) {
    if (g_stop.load(std::memory_order_relaxed)) break;

    // try to claim one item
    int p = slot->load(std::memory_order_relaxed);
    bool got = false;
    while (p > 0) {
      if (slot->compare_exchange_weak(p, p - 1, std::memory_order_relaxed)) { got = true; break; }
    }
    if (got) { c->consumed.fetch_add(1, std::memory_order_relaxed); continue; }

    uint64_t r = rng.next();
    if (((r >> 20) & 127u) == 0u) std::this_thread::yield();
    spin((unsigned)(r & 31u));                   // desynchronize from producers

    c->nf->prepare_wait((size_t)wid);
    if (slot->load(std::memory_order_relaxed) > 0 ||
        g_stop.load(std::memory_order_relaxed)) {
      c->nf->cancel_wait((size_t)wid);
      continue;
    }
    c->nf->commit_wait((size_t)wid);
  }
  c->exited.fetch_add(1, std::memory_order_release);
}

static Cell* make_cell(int nc, int np, int mode, bool per_target, const char* name) {
  Cell* c = new Cell();
  c->nf = new tf::NonblockingNotifier((size_t)nc);   // leaked on purpose
  c->nc = nc; c->np = np; c->mode = mode; c->per_target = per_target; c->name = name;
  c->nwork = per_target ? nc : 1;
  c->work = new std::atomic<int>[c->nwork];
  for (int i = 0; i < c->nwork; ++i) c->work[i].store(0, std::memory_order_relaxed);
  return c;
}

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;

  std::vector<Cell*> cells;
  cells.push_back(make_cell(1, 1, M_ONE, false, "A[1c/1p/notify_one]"));
  cells.push_back(make_cell(1, 2, M_ONE, false, "B[1c/2p/notify_one]"));
  cells.push_back(make_cell(3, 1, M_N,   false, "C[3c/1p/notify_n(2)]"));
  cells.push_back(make_cell(3, 1, M_ALL, true,  "D[3c/1p/notify_all/per-target]"));
  if (hc >= 8) {
    cells.push_back(make_cell(2, 2, M_ALL, true, "E[2c/2p/notify_all/per-target]"));
  }

  std::vector<std::thread> threads;
  for (Cell* c : cells) {
    for (int i = 0; i < c->nc; ++i) threads.emplace_back(consumer_fn, c, i);
    for (int i = 0; i < c->np; ++i) threads.emplace_back(producer_fn, c, i);
  }

  const auto t0 = clk::now();
  const auto BUDGET   = std::chrono::seconds(10);
  const auto CONFIRM  = std::chrono::milliseconds(750);
  const auto NOPROG   = std::chrono::seconds(5);
  const auto ROUNDCAP = std::chrono::seconds(8);
  const int  MAX_ROUNDS = 40000;

  int completed = 0;

  for (int round = 1; round <= MAX_ROUNDS; ++round) {

    if (clk::now() - t0 >= BUDGET) break;

    std::fprintf(stderr, "ROUND %d\n", round);

    auto rstart = clk::now();
    for (Cell* c : cells) {
      c->prod_done.store(0, std::memory_order_relaxed);
      uint64_t cur = c->consumed.load(std::memory_order_relaxed);
      c->last_seen   = cur;
      c->target      = cur + (uint64_t)c->np * (uint64_t)g_items;
      c->last_change = rstart;
      c->stuck       = false;
    }

    g_round.fetch_add(1, std::memory_order_release);
    g_round.notify_all();

    for (;;) {
      bool all_done = true;
      auto now = clk::now();

      for (Cell* c : cells) {
        uint64_t cons = c->consumed.load(std::memory_order_relaxed);
        if (cons != c->last_seen) {
          c->last_seen = cons; c->last_change = now; c->stuck = false;
        }
        bool pdone = (c->prod_done.load(std::memory_order_acquire) == c->np);
        if (cons >= c->target && pdone) continue;      // this cell is finished

        all_done = false;
        if (cons >= c->target || !pdone) continue;     // producers still active

        // producers are idle for this round; is everything wedged?
        int pending = 0;
        for (int i = 0; i < c->nwork; ++i) {
          pending += c->work[i].load(std::memory_order_relaxed);
        }
        size_t parked = c->nf->num_waiters();
        bool wedged = (pending > 0) && (parked == (size_t)c->nc);

        if (wedged) {
          if (!c->stuck) { c->stuck = true; c->stuck_since = now; }
          else if (now - c->stuck_since > CONFIRM) {
            std::fprintf(stderr,
              "cell %s: consumed %llu/%llu, %d item(s) pending, "
              "all %d consumer(s) parked (kWaiting), all %d producer(s) idle, "
              "state unchanged for %lld ms\n",
              c->name,
              (unsigned long long)cons, (unsigned long long)c->target,
              pending, c->nc, c->np,
              (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                  now - c->stuck_since).count());
            fail("lost wakeup: every waiter is parked while work is pending "
                 "and no notifier is running");
          }
        }
        else {
          c->stuck = false;
        }

        if ((pending > 0) && (now - c->last_change > NOPROG)) {
          std::fprintf(stderr,
            "cell %s: consumed %llu/%llu, %d pending, %zu parked\n",
            c->name, (unsigned long long)cons, (unsigned long long)c->target,
            pending, parked);
          fail("stall: no consumer progress for 5s while work is pending "
               "and producers are idle");
        }
      }

      if (all_done) break;

      if (now - rstart > ROUNDCAP) {
        fail("round did not complete within 8 seconds (probable lost wakeup)");
      }

      if (now - rstart < std::chrono::milliseconds(1)) {
        for (int i = 0; i < 64; ++i) cpu_relax();
      }
      else {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    }

    completed = round;
  }

  // ---- shutdown -----------------------------------------------------------
  g_stop.store(true, std::memory_order_seq_cst);
  g_round.fetch_add(1, std::memory_order_release);
  g_round.notify_all();

  auto sd = clk::now();
  for (;;) {
    bool out = true;
    for (Cell* c : cells) {
      if (c->exited.load(std::memory_order_acquire) < c->nc + c->np) { out = false; break; }
    }
    if (out) break;
    for (Cell* c : cells) c->nf->notify_all();
    g_round.notify_all();
    if (clk::now() - sd > std::chrono::seconds(3)) {
      for (Cell* c : cells) {
        std::fprintf(stderr, "cell %s: %d/%d threads exited, %zu still parked\n",
                     c->name, c->exited.load(), c->nc + c->np, c->nf->num_waiters());
      }
      fail("lost wakeup: threads stayed parked across repeated notify_all() "
           "during shutdown");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  for (auto& t : threads) t.join();

  for (Cell* c : cells) {
    if (c->nf->num_waiters() != 0) {
      fail("waiters still registered as kWaiting after all threads exited");
    }
    for (int i = 0; i < c->nwork; ++i) {
      if (c->work[i].load(std::memory_order_relaxed) != 0) {
        fail("work items were left unconsumed at the end of the test");
      }
    }
  }

  std::fprintf(stderr, "OK: %d rounds completed, no lost wakeup detected\n", completed);
  return 0;
}

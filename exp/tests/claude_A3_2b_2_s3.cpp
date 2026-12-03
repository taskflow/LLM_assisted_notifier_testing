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

static std::chrono::steady_clock::time_point g_t0;

static inline double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - g_t0).count();
}

static inline void relax() {
#if defined(__GNUC__) || defined(__clang__)
  asm volatile("" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// very fine grained delay: ~1 cycle per unit, used to sweep the race window
static inline void tiny_spin(unsigned n) {
  for(unsigned i = 0; i < n; ++i) { relax(); }
}

static inline uint32_t xrand(uint32_t& s) {
  s ^= s << 13; s ^= s >> 17; s ^= s << 5;
  return s;
}

// ---------------------------------------------------------------------------
// Phase 1: pairs of (waiter, notifier) threads, each pair with a PRIVATE
// notifier so that a single lost wakeup becomes a permanent hang.
// ---------------------------------------------------------------------------

struct PairState {
  tf::AtomicNotifier notifier;                   // size 2 so notify_n(1) != notify_all
  alignas(128) std::atomic<uint64_t> flag;       // predicate (monotonic iteration id)
  alignas(128) std::atomic<uint64_t> bar;        // 2-party per-iteration rendezvous
  alignas(128) std::atomic<uint64_t> progress;   // iterations completed by waiter
  alignas(128) std::atomic<uint64_t> sent;       // iterations completed by notifier
  PairState() : notifier(2), flag(0), bar(0), progress(0), sent(0) {}
};

static inline void rendezvous(std::atomic<uint64_t>& bar, uint64_t it) {
  bar.fetch_add(1, std::memory_order_acq_rel);
  const uint64_t target = 2 * it;
  unsigned spins = 0;
  while(bar.load(std::memory_order_acquire) < target) {
    if(++spins >= 256) { std::this_thread::yield(); spins = 0; }
    else               { relax(); }
  }
}

static void pair_waiter(PairState* s, uint64_t iters, unsigned round) {
  for(uint64_t it = 1; it <= iters; ++it) {
    rendezvous(s->bar, it);

    // small waiter-side offset, so that the (waiter, notifier) delay grid is swept
    tiny_spin(static_cast<unsigned>(((it >> 6) + round) & 7u));

    // canonical wait protocol
    while(s->flag.load(std::memory_order_seq_cst) != it) {
      s->notifier.prepare_wait(0);
      if(s->flag.load(std::memory_order_seq_cst) == it) {
        s->notifier.cancel_wait(0);
        break;
      }
      s->notifier.commit_wait(0);
    }
    s->progress.fetch_add(1, std::memory_order_release);
  }
}

static void pair_notifier(PairState* s, uint64_t iters, unsigned round) {
  for(uint64_t it = 1; it <= iters; ++it) {
    rendezvous(s->bar, it);

    if((it & 255u) == 0) {
      tiny_spin(20000);            // make sure the waiter is really parked in _state.wait
    }
    else {
      // sweep the notify offset across the whole Dekker window, phase-shifted per round
      tiny_spin(static_cast<unsigned>((it * 7u + round * 11u) & 63u));
    }

    s->flag.store(it, std::memory_order_seq_cst);   // predicate first ...
    switch(it % 3) {                                // ... then notify (all code paths)
      case 0:  s->notifier.notify_one();  break;
      case 1:  s->notifier.notify_all();  break;
      default: s->notifier.notify_n(1);   break;
    }
    s->sent.fetch_add(1, std::memory_order_release);
  }
}

static void run_pair_phase(size_t P, uint64_t iters, unsigned round) {

  PairState* st = new PairState[P];

  std::vector<std::thread> ths;
  ths.reserve(2 * P);
  for(size_t i = 0; i < P; ++i) ths.emplace_back(pair_waiter,   &st[i], iters, round);
  for(size_t i = 0; i < P; ++i) ths.emplace_back(pair_notifier, &st[i], iters, round);

  // watchdog: zero global progress for 4s == deadlock (a correct impl needs microseconds)
  uint64_t last_total = 0;
  double   last_change = now_s();
  for(;;) {
    uint64_t total = 0;
    bool done = true;
    for(size_t i = 0; i < P; ++i) {
      uint64_t p = st[i].progress.load(std::memory_order_acquire);
      total += p;
      if(p < iters) done = false;
    }
    if(done) break;

    double t = now_s();
    if(total != last_total) { last_total = total; last_change = t; }
    else if(t - last_change > 4.0) {
      std::fprintf(stderr, "stalled pairs:");
      for(size_t i = 0; i < P; ++i) {
        uint64_t p = st[i].progress.load();
        if(p < iters) {
          std::fprintf(stderr, " [pair %zu waiter_it=%llu notifier_it=%llu flag=%llu waiters=%zu]",
            i, (unsigned long long)p,
            (unsigned long long)st[i].sent.load(),
            (unsigned long long)st[i].flag.load(),
            st[i].notifier.num_waiters());
        }
      }
      std::fprintf(stderr, "\n");
      fail("lost wakeup: waiter stuck in commit_wait although predicate was set and notify() was called");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }

  for(auto& t : ths) t.join();

  for(size_t i = 0; i < P; ++i) {
    if(st[i].notifier.num_waiters() != 0) {
      fail("waiter count is non-zero after all waiters finished (state corruption)");
    }
    if(st[i].progress.load() != iters || st[i].sent.load() != iters) {
      fail("handshake accounting mismatch in pair phase");
    }
  }

  delete[] st;
}

// ---------------------------------------------------------------------------
// Phase 2: producer/consumer with strict accounting, one shared notifier.
// Invariant: it is impossible to end up with produced > consumed while every
// consumer sleeps inside commit_wait.
// ---------------------------------------------------------------------------

struct QueueState {
  tf::AtomicNotifier notifier;
  alignas(128) std::atomic<int64_t>  tasks;
  alignas(128) std::atomic<uint64_t> produced;
  alignas(128) std::atomic<uint64_t> consumed;
  alignas(128) std::atomic<uint64_t> exited;
  alignas(128) std::atomic<uint64_t> prod_done;
  alignas(128) std::atomic<bool>     stop;
  explicit QueueState(size_t W)
    : notifier(W), tasks(0), produced(0), consumed(0),
      exited(0), prod_done(0), stop(false) {}
};

static void consumer_fn(QueueState* q, size_t id) {
  for(;;) {
    // try to grab one item
    bool got = false;
    int64_t t = q->tasks.load(std::memory_order_seq_cst);
    while(t > 0) {
      if(q->tasks.compare_exchange_weak(t, t - 1,
             std::memory_order_seq_cst, std::memory_order_seq_cst)) {
        got = true;
        break;
      }
    }
    if(got) { q->consumed.fetch_add(1, std::memory_order_seq_cst); continue; }

    if(q->stop.load(std::memory_order_seq_cst)) break;

    q->notifier.prepare_wait(id);
    if(q->tasks.load(std::memory_order_seq_cst) > 0 ||
       q->stop.load(std::memory_order_seq_cst)) {
      q->notifier.cancel_wait(id);
      continue;
    }
    q->notifier.commit_wait(id);
  }
  q->exited.fetch_add(1, std::memory_order_seq_cst);
}

static void producer_fn(QueueState* q, uint64_t items, uint32_t seed, size_t W) {
  uint32_t s = seed * 2654435761u + 12345u;
  for(uint64_t i = 0; i < items; ++i) {
    uint32_t r = xrand(s);
    tiny_spin(r & 255u);                                  // sub-microsecond gap
    q->produced.fetch_add(1, std::memory_order_seq_cst);
    q->tasks.fetch_add(1, std::memory_order_seq_cst);     // predicate first
    uint32_t k = (r >> 8) & 15u;                          // then notify
    if(k == 0)                    q->notifier.notify_all();
    else if(k == 1 && W >= 3)     q->notifier.notify_n(2);
    else                          q->notifier.notify_one();
  }
  q->prod_done.fetch_add(1, std::memory_order_seq_cst);
}

static void run_queue_phase(size_t W, uint64_t items, unsigned round) {

  const size_t NPROD = 2;
  QueueState* q = new QueueState(W);

  std::vector<std::thread> ths;
  ths.reserve(W + NPROD);
  for(size_t i = 0; i < W; ++i) ths.emplace_back(consumer_fn, q, i);
  for(size_t i = 0; i < NPROD; ++i)
    ths.emplace_back(producer_fn, q, items, (uint32_t)(round * 131u + i), W);

  const uint64_t total_items = items * NPROD;

  uint64_t last = 0;
  double   last_change = now_s();
  while(q->consumed.load(std::memory_order_seq_cst) < total_items) {
    uint64_t c = q->consumed.load(std::memory_order_seq_cst);
    double t = now_s();
    if(c != last) { last = c; last_change = t; }
    else {
      double stalled = t - last_change;
      bool pending = q->produced.load(std::memory_order_seq_cst) > c;
      if(pending && stalled > 4.0) {
        std::fprintf(stderr,
          "queue stall: produced=%llu consumed=%llu pending_tasks=%lld sleeping=%zu prod_done=%llu\n",
          (unsigned long long)q->produced.load(), (unsigned long long)c,
          (long long)q->tasks.load(), q->notifier.num_waiters(),
          (unsigned long long)q->prod_done.load());
        fail("lost wakeup: work items pending but all consumers remain blocked in commit_wait");
      }
      if(stalled > 6.0) {
        fail("no progress for 6s with no pending work (unexpected stall in notifier)");
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }

  // teardown: repeated notify_all makes shutdown robust, so this can only fail on a real hang
  q->stop.store(true, std::memory_order_seq_cst);
  double t0 = now_s();
  while(q->exited.load(std::memory_order_seq_cst) < W) {
    q->notifier.notify_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if(now_s() - t0 > 3.0) {
      fail("consumers did not wake up after repeated notify_all() at shutdown (lost wakeup)");
    }
  }

  for(auto& t : ths) t.join();

  if(q->consumed.load() != total_items || q->tasks.load() != 0) {
    fail("item accounting mismatch after queue phase");
  }
  if(q->notifier.num_waiters() != 0) {
    fail("waiter count is non-zero after all consumers exited (state corruption)");
  }

  delete q;
}

// ---------------------------------------------------------------------------

int main() {
  g_t0 = std::chrono::steady_clock::now();

  unsigned H = std::thread::hardware_concurrency();
  if(H == 0) H = 4;

  const size_t P = (size_t)std::min<unsigned>(std::max<unsigned>(H, 2u), 8u);  // handshake pairs
  const size_t W = (size_t)std::min<unsigned>(std::max<unsigned>(H, 3u), 8u);  // consumers

  const uint64_t PAIR_ITERS = 2000;
  const uint64_t ITEMS      = 1500;

  for(unsigned round = 1; round <= 1000000u; ++round) {
    if(now_s() > 10.0) break;                 // keep worst case well under 25s
    std::fprintf(stderr, "ROUND %u\n", round);
    run_pair_phase(P, PAIR_ITERS, round);
    run_queue_phase(W, ITEMS, round);
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

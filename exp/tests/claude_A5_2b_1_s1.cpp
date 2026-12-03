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

#include <memory>
#include <algorithm>
#include <cstdint>

using clk = std::chrono::steady_clock;
static clk::time_point g_t0;

static double secs() {
  return std::chrono::duration<double>(clk::now() - g_t0).count();
}

// tiny, portable, non-optimizable delay used to sweep the race window
static inline void busy_delay(unsigned n) {
  for (volatile unsigned i = 0; i < n; ++i) { /* nothing */ }
}

// ===========================================================================
// Phase A: force *all* threads into the committed waiter state, then notify
//          and count the wakeups exactly.
// ===========================================================================
static void phase_committed(unsigned N, unsigned round) {

  tf::AtomicNotifier nf(N);

  std::atomic<unsigned> go{0};
  std::atomic<unsigned> committed{0};   // reached commit_wait()
  std::atomic<unsigned> woke{0};        // returned from commit_wait()

  std::vector<std::thread> ts;
  ts.reserve(N);

  for (unsigned w = 0; w < N; ++w) {
    ts.emplace_back([&, w] {
      while (go.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
      }
      // predicate is *never* satisfied here: every thread must block
      nf.prepare_wait(w);
      committed.fetch_add(1, std::memory_order_release);
      nf.commit_wait(w);
      woke.fetch_add(1, std::memory_order_release);
    });
  }

  go.store(1, std::memory_order_release);

  // ---- 1. wait until every thread is a committed waiter --------------------
  auto t0 = clk::now();
  while (committed.load(std::memory_order_acquire) != N) {
    if (clk::now() - t0 > std::chrono::seconds(5)) {
      fail("timeout: waiters never reached commit_wait()");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (nf.num_waiters() != N) {
    std::fprintf(stderr, "  num_waiters()=%zu expected=%u\n",
                 nf.num_waiters(), N);
    fail("num_waiters() does not match the number of committed waiters");
  }
  // let everybody actually park inside the futex wait
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  if (woke.load(std::memory_order_acquire) != 0) {
    fail("a waiter returned from commit_wait() although nobody notified");
  }

  // ---- 2. wake a strict subset --------------------------------------------
  const unsigned k = std::max(1u, N / 3u);
  nf.notify_n(k);

  t0 = clk::now();
  while (woke.load(std::memory_order_acquire) < k) {
    if (clk::now() - t0 > std::chrono::seconds(3)) {
      std::fprintf(stderr, "  round %u: notify_n(%u) -> woke=%u waiters=%zu\n",
                   round, k, woke.load(), nf.num_waiters());
      fail("timeout: notify_n() failed to wake the requested number of "
           "committed waiters (lost wakeup)");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  unsigned after_n = woke.load(std::memory_order_acquire);
  if (after_n > k) {
    // allowed by the interface (epoch bump is global) but worth reporting
    std::fprintf(stderr, "  note: notify_n(%u) woke %u waiters\n", k, after_n);
  }

  // ---- 3. wake everybody, expect *exactly* N wakeups -----------------------
  nf.notify_all();

  t0 = clk::now();
  while (woke.load(std::memory_order_acquire) != N) {
    if (clk::now() - t0 > std::chrono::seconds(3)) {
      std::fprintf(stderr, "  round %u: after notify_all(): woke=%u expected=%u "
                           "waiters=%zu\n",
                   round, woke.load(), N, nf.num_waiters());
      fail("timeout: notify_all() did not wake all committed waiters "
           "(lost wakeup)");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  for (auto& t : ts) t.join();

  if (woke.load() != N) {
    fail("wrong number of wakeups after notify_all()");
  }
  if (nf.num_waiters() != 0) {
    fail("waiter count corrupted: not zero after all waiters left");
  }
}

// ===========================================================================
// Phase B: Dekker-style race between the waiting protocol and notify_one().
//          One notifier thread per waiter thread, one notifier object per
//          pair, so notify_one() has exactly one legal target: every single
//          notification *must* wake its waiter.
// ===========================================================================
struct alignas(128) Pair {
  tf::AtomicNotifier nf;
  alignas(128) std::atomic<uint32_t> pred;     // user predicate
  alignas(128) std::atomic<uint32_t> ready;    // waiter -> notifier handshake
  alignas(128) std::atomic<uint32_t> done;     // completed iterations
  alignas(128) std::atomic<uint32_t> blocked;  // iterations that committed
  Pair() : nf(1), pred(0), ready(0), done(0), blocked(0) {}
};

static void phase_race(unsigned P, unsigned iters, unsigned round) {

  std::vector<std::unique_ptr<Pair>> pairs;
  for (unsigned i = 0; i < P; ++i) pairs.push_back(std::make_unique<Pair>());

  std::vector<std::thread> ts;
  ts.reserve(2 * P);

  for (unsigned i = 0; i < P; ++i) {
    Pair* p = pairs[i].get();

    // ------------------------- waiter ------------------------------------
    ts.emplace_back([p, iters] {
      for (unsigned it = 1; it <= iters; ++it) {
        p->ready.store(it, std::memory_order_release);
        busy_delay(((it >> 6) & 15u) * 4u);          // sweep the window

        if (p->pred.load(std::memory_order_relaxed) != it) {
          p->nf.prepare_wait(0);
          if (p->pred.load(std::memory_order_relaxed) != it) {
            p->blocked.fetch_add(1, std::memory_order_relaxed);
            p->nf.commit_wait(0);                    // <-- must be woken
          }
          else {
            p->nf.cancel_wait(0);
          }
        }
        unsigned s = 0;
        while (p->pred.load(std::memory_order_acquire) != it) {
          if (++s > (1u << 16)) { std::this_thread::yield(); s = 0; }
        }
        p->done.store(it, std::memory_order_release);
      }
    });

    // ------------------------- notifier ----------------------------------
    ts.emplace_back([p, iters] {
      for (unsigned it = 1; it <= iters; ++it) {
        unsigned s = 0;
        while (p->ready.load(std::memory_order_acquire) != it) {
          if (++s > (1u << 16)) { std::this_thread::yield(); s = 0; }
        }
        busy_delay(it & 63u);                        // sweep the window
        // documented usage: set predicate, then notify.  The notifier is
        // responsible for the store->load barrier inside notify_one().
        p->pred.store(it, std::memory_order_relaxed);
        p->nf.notify_one();

        s = 0;
        while (p->done.load(std::memory_order_acquire) != it) {
          if (++s > (1u << 16)) { std::this_thread::yield(); s = 0; }
        }
      }
    });
  }

  // ---------------------------- watchdog ----------------------------------
  const uint64_t target = static_cast<uint64_t>(iters) * P;
  uint64_t last = 0;
  int stalls = 0;
  for (;;) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    uint64_t tot = 0;
    for (auto& p : pairs) tot += p->done.load(std::memory_order_relaxed);
    if (tot >= target) break;
    if (tot == last) {
      if (++stalls >= 80) {                          // 4 s without progress
        for (unsigned i = 0; i < P; ++i) {
          Pair* p = pairs[i].get();
          std::fprintf(stderr,
            "  round %u pair %u: ready=%u pred=%u done=%u waiters=%zu "
            "committed=%u\n",
            round, i,
            (unsigned)p->ready.load(), (unsigned)p->pred.load(),
            (unsigned)p->done.load(), p->nf.num_waiters(),
            (unsigned)p->blocked.load());
        }
        fail("deadlock: a waiter is still blocked in commit_wait() although "
             "its predicate was set and notify_one() was called "
             "(lost wakeup)");
      }
    }
    else {
      stalls = 0;
      last = tot;
    }
  }

  for (auto& t : ts) t.join();

  uint64_t committed_total = 0;
  for (unsigned i = 0; i < P; ++i) {
    if (pairs[i]->done.load() != iters) {
      fail("a pair did not complete all iterations");
    }
    if (pairs[i]->nf.num_waiters() != 0) {
      fail("waiter count leaked after the race phase");
    }
    committed_total += pairs[i]->blocked.load();
  }
  std::fprintf(stderr, "  race phase ok (%llu/%llu iterations really blocked)\n",
               (unsigned long long)committed_total,
               (unsigned long long)target);
}

// ===========================================================================
int main() {
  g_t0 = clk::now();

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;

  const unsigned N = std::min(8u, std::max(3u, hw));           // phase A
  const unsigned P = std::min(4u, std::max(1u, hw / 2u));      // phase B pairs
  const unsigned ITERS = 30000;

  for (unsigned round = 1; round <= 12; ++round) {
    if (secs() > 10.0) break;                                  // time budget
    std::fprintf(stderr, "ROUND %u\n", round);
    phase_committed(N, round);
    phase_race(P, ITERS, round);
  }

  std::fprintf(stderr, "no bug found (%.1fs)\n", secs());
  return 0;
}

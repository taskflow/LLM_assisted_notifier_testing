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

using namespace std::chrono;

static inline void cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  static volatile int sink = 0;
  sink = sink + 1;
#endif
}

static inline void spin(unsigned n) {
  for (unsigned i = 0; i < n; ++i) cpu_pause();
}

static inline uint32_t xs32(uint32_t& s) {
  s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s;
}

// ---------------------------------------------------------------------------
// per-round shared state

struct Round {
  tf::AtomicNotifier*   nf {nullptr};
  std::atomic<uint64_t> tokens   {0};   // the user predicate: work available
  std::atomic<uint64_t> consumed {0};   // progress counter
  std::atomic<uint32_t> sleepers {0};   // #consumers committed to blocking
  std::atomic<uint32_t> exited   {0};
  std::atomic<bool>     stop     {false};
};

// Textbook usage of the notifier (identical in shape to the doc comment):
//   if (predicate) act();
//   prepare_wait(); if (predicate) { cancel_wait(); act(); } else commit_wait();
static void consumer_fn(Round* r, size_t id) {
  for (;;) {
    uint64_t t = r->tokens.load(std::memory_order_acquire);
    bool got = false;
    while (t != 0) {
      if (r->tokens.compare_exchange_weak(t, t - 1,
            std::memory_order_acq_rel, std::memory_order_acquire)) {
        got = true;
        break;
      }
    }
    if (got) {
      r->consumed.fetch_add(1, std::memory_order_acq_rel);
      continue;
    }
    if (r->stop.load(std::memory_order_acquire)) break;

    r->nf->prepare_wait(id);                    // contains a seq_cst fence
    if (r->tokens.load(std::memory_order_acquire) != 0 ||
        r->stop.load(std::memory_order_acquire)) {
      r->nf->cancel_wait(id);
      continue;
    }
    // published *after* the re-check: the producer uses this to fire the
    // notification exactly while we are entering commit_wait().
    r->sleepers.fetch_add(1, std::memory_order_acq_rel);
    r->nf->commit_wait(id);
    r->sleepers.fetch_sub(1, std::memory_order_acq_rel);
  }
  r->exited.fetch_add(1, std::memory_order_release);
}

// ---------------------------------------------------------------------------

static void run_round(size_t C, uint32_t& rng, steady_clock::time_point round_end) {

  tf::AtomicNotifier nf(C);         // on the stack: exit() will not run ~AtomicNotifier
  Round r;
  r.nf = &nf;

  std::vector<std::thread> cons;
  cons.reserve(C);
  for (size_t i = 0; i < C; ++i) cons.emplace_back(consumer_fn, &r, i);

  uint64_t produced = 0;

  while (steady_clock::now() < round_end) {

    // ---- phase 1: align with a waiter that is entering commit_wait() ------
    if ((xs32(rng) & 7u) != 0u) {
      auto lim = steady_clock::now() + milliseconds(20);
      while (r.sleepers.load(std::memory_order_acquire) < C) {
        if (steady_clock::now() > lim) break;   // not a failure, just proceed
        spin(32);
        std::this_thread::yield();
      }
    }

    // ---- phase 2: jitter, to sweep the whole bump->CAS window -------------
    uint32_t k = xs32(rng);
    switch (k & 3u) {
      case 0:  break;                                                  // fire now
      case 1:  spin(k % 64u);   break;                                 // ~ns
      case 2:  spin(k % 2048u); break;                                 // ~µs
      default: std::this_thread::sleep_for(microseconds(k % 60u));     // deep sleep
               break;
    }

    // ---- phase 3: make the predicate true, then notify -------------------
    r.tokens.fetch_add(1, std::memory_order_release);
    ++produced;
    nf.notify_one();

    // ---- phase 4: this notification is a detection point -----------------
    auto dl = steady_clock::now() + milliseconds(1200);
    while (r.consumed.load(std::memory_order_acquire) < produced) {
      if (steady_clock::now() > dl) {
        fail("lost wakeup: a token was published and notify_one() was issued, "
             "but no waiter consumed it within 1.2s (waiter still blocked "
             "inside commit_wait)");
      }
      spin(64);
      std::this_thread::yield();
    }
  }

  // ---- shutdown: notify_all() is retried, so it must always succeed -------
  r.stop.store(true, std::memory_order_release);
  auto dl = steady_clock::now() + seconds(2);
  while (r.exited.load(std::memory_order_acquire) < C) {
    nf.notify_all();
    if (steady_clock::now() > dl) {
      fail("lost wakeup: waiters stayed blocked in commit_wait for 2s despite "
           "repeated notify_all() after the stop flag was set");
    }
    std::this_thread::sleep_for(milliseconds(1));
  }

  for (auto& t : cons) t.join();    // safe: every consumer has exited
}

// ---------------------------------------------------------------------------

int main() {

  const auto t_start = steady_clock::now();
  const auto budget  = milliseconds(18000);

  // "Ballast": keep the internal proxy-wait pool of every bucket populated so
  // that notify_one() actually performs a FUTEX_WAKE syscall, which widens the
  // window between the internal version bump and the epoch CAS.
  constexpr size_t NB = 8;                     // 8-byte stride covers all buckets
  std::vector<std::atomic<uint64_t>> ballast(NB);
  std::vector<std::thread> bthreads;
  bthreads.reserve(NB);
  for (size_t i = 0; i < NB; ++i) {
    bthreads.emplace_back([&ballast, i] {
      while (ballast[i].load(std::memory_order_acquire) == 0) {
        ballast[i].wait(0, std::memory_order_relaxed);
      }
    });
  }

  uint32_t rng = 0x9e3779b9u;
  const size_t cfg[] = {1, 1, 1, 2, 1, 1, 4, 2};   // mostly 1 consumer
  const size_t ncfg  = sizeof(cfg) / sizeof(cfg[0]);

  int round = 0;
  while (steady_clock::now() - t_start < budget) {
    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);
    size_t C = cfg[(size_t)(round - 1) % ncfg];
    run_round(C, rng, steady_clock::now() + milliseconds(100));
  }

  for (size_t i = 0; i < NB; ++i) {
    ballast[i].store(1, std::memory_order_release);
    ballast[i].notify_all();
  }
  for (auto& t : bthreads) t.join();

  std::fprintf(stderr, "no lost wakeup observed in %d rounds\n", round);
  return 0;
}

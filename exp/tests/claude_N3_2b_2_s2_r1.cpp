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

using Clock = std::chrono::steady_clock;

inline void cpu_relax(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
#if defined(__i386__) || defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
  }
}

struct Shared {
  alignas(64) std::atomic<long>     tasks    {0};   // item predicate (phase B)
  alignas(64) std::atomic<long>     consumed {0};
  alignas(64) std::atomic<uint64_t> gen      {0};   // generation predicate (phase A)
  alignas(64) std::atomic<uint64_t> hold     {0};   // release barrier for woken workers
  alignas(64) std::atomic<int>      awake    {0};   // wakeups observed in current probe
  alignas(64) std::atomic<int>      exited   {0};
  alignas(64) std::atomic<bool>     done     {false};
};

inline bool try_take(Shared& sh) {
  long t = sh.tasks.load(std::memory_order_acquire);
  while(t > 0) {
    if(sh.tasks.compare_exchange_weak(t, t - 1,
                                      std::memory_order_acq_rel,
                                      std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

// Canonical waiter loop.  The wait predicate is
//     (tasks > 0) || (gen != my_gen) || done
void worker(tf::NonblockingNotifier* nf, Shared* sh, size_t wid) {

  uint64_t my_gen = 0;
  uint32_t rng    = static_cast<uint32_t>(wid) * 2654435761u + 12345u;

  for(;;) {

    if(sh->done.load(std::memory_order_acquire)) break;

    // ---- item predicate -------------------------------------------------
    bool got = false;
    while(try_take(*sh)) {
      sh->consumed.fetch_add(1, std::memory_order_acq_rel);
      got = true;
    }
    if(got) continue;

    // ---- generation predicate (phase A accounting) ----------------------
    uint64_t g = sh->gen.load(std::memory_order_seq_cst);
    if(g != my_gen) {
      my_gen = g;
      sh->awake.fetch_add(1, std::memory_order_acq_rel);
      // Stay out of the notifier until the controller releases this
      // generation, so a woken waiter can never re-park and swallow a
      // second notification belonging to the same probe.
      while(sh->hold.load(std::memory_order_acquire) < g &&
            !sh->done.load(std::memory_order_acquire)) {
        cpu_relax(32);
      }
      continue;
    }

    // ---- two-phase wait -------------------------------------------------
    nf->prepare_wait(wid);

    // Randomized delay: widens the window between publishing the intent to
    // wait and the re-check / stack push, which makes concurrent state
    // mutations (and therefore CAS failures inside the notifier) likely.
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    if(rng & 3u) {
      cpu_relax(rng & 63u);
    }

    if(sh->tasks.load(std::memory_order_seq_cst) > 0 ||
       sh->gen.load(std::memory_order_seq_cst) != my_gen ||
       sh->done.load(std::memory_order_seq_cst)) {
      nf->cancel_wait(wid);
      continue;
    }

    nf->commit_wait(wid);   // parks until notified

    // Bounded spin so that a delivered wakeup is attributed to the generation
    // that caused it (pure paranoia about store visibility; a correct wakeup
    // is always accompanied by an already-published predicate change).
    for(int i = 0; i < 50000; ++i) {
      if(sh->gen.load(std::memory_order_seq_cst) != my_gen ||
         sh->tasks.load(std::memory_order_acquire) > 0  ||
         sh->done.load(std::memory_order_acquire)) {
        break;
      }
      cpu_relax(1);
    }
  }

  sh->exited.fetch_add(1, std::memory_order_release);
}

bool wait_all_parked(tf::NonblockingNotifier& nf, size_t W,
                     std::chrono::milliseconds tmo) {
  const auto dl = Clock::now() + tmo;
  for(;;) {
    size_t n = nf.num_waiters();
    if(n > W) {
      fail("num_waiters() exceeds the number of waiters in the notifier");
    }
    if(n == W) return true;
    if(Clock::now() > dl) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

// Wait until sh.consumed reaches `target`; a lost wakeup shows up as a stall.
void await(tf::NonblockingNotifier& nf, Shared& sh, long target, int round) {

  const auto t0       = Clock::now();
  const auto spin_end = t0 + std::chrono::milliseconds(2);
  const auto deadline = t0 + std::chrono::seconds(3);

  for(;;) {
    long c = sh.consumed.load(std::memory_order_acquire);
    if(c > target) {
      fail("consumed more items than were produced (predicate corruption)");
    }
    if(c == target) return;

    auto now = Clock::now();
    if(now < spin_end) { cpu_relax(64); continue; }

    if(now > deadline) {
      long stuck_at = sh.consumed.load(std::memory_order_acquire);
      nf.notify_all();                       // rescue attempt
      const auto d2 = Clock::now() + std::chrono::seconds(2);
      for(;;) {
        if(sh.consumed.load(std::memory_order_acquire) == target) {
          char buf[320];
          std::snprintf(buf, sizeof(buf),
            "lost wakeup in round %d (ping-pong through notify_n): %ld of %ld "
            "items pending with all waiters parked for 3s; progress resumed "
            "only after an extra notify_all",
            round, target - stuck_at, target);
          fail(buf);
        }
        if(Clock::now() > d2) {
          char buf[320];
          std::snprintf(buf, sizeof(buf),
            "deadlock in round %d: %ld of %ld items still unconsumed 5s after "
            "notification, even after an extra notify_all",
            round, target - sh.consumed.load(std::memory_order_acquire), target);
          fail(buf);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;

  size_t W = static_cast<size_t>(hw) * 2;
  if(W < 4)  W = 4;
  if(W > 16) W = 16;

  Shared sh;
  tf::NonblockingNotifier nf(W);

  std::vector<std::thread> ts;
  ts.reserve(W);
  for(size_t i = 0; i < W; ++i) {
    ts.emplace_back(worker, &nf, &sh, i);
  }

  const auto t_begin  = Clock::now();
  const auto deadline = t_begin + std::chrono::milliseconds(10000);

  long     produced = 0;
  int      round    = 0;
  uint32_t rng      = 987654321u;

  while(Clock::now() < deadline) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    // ======================================================================
    // Phase A: deterministic wakeup accounting for notify_n().
    // All W waiters are committed and parked; nothing else touches the
    // notifier.  notify_n(K) with 2 <= K < W must wake exactly K of them.
    // ======================================================================
    for(int ki = 0; ki < 4; ++ki) {

      rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;

      size_t K;
      switch(ki) {
        case 0:  K = 2;                       break;
        case 1:  K = W / 2;                   break;
        case 2:  K = W - 1;                   break;
        default: K = 2 + (rng % (W - 2));     break;
      }
      if(K < 2)     K = 2;
      if(K > W - 1) K = W - 1;

      if(!wait_all_parked(nf, W, std::chrono::milliseconds(4000))) {
        // Could not reach a quiescent state in time; skip this probe rather
        // than report a false positive.
        std::fprintf(stderr, "note: pool not fully parked, skipping probe\n");
        break;
      }

      sh.awake.store(0, std::memory_order_seq_cst);
      uint64_t g = sh.gen.load(std::memory_order_relaxed) + 1;
      sh.gen.store(g, std::memory_order_seq_cst);   // publish the predicate

      nf.notify_n(K);                                // ask for K wakeups

      const auto dl = Clock::now() + std::chrono::milliseconds(1000);
      while(sh.awake.load(std::memory_order_acquire) < static_cast<int>(K) &&
            Clock::now() < dl) {
        cpu_relax(64);
      }

      int got = sh.awake.load(std::memory_order_acquire);
      if(got < static_cast<int>(K)) {
        // Prove the wakeups were lost (not merely slow): an extra notify_all
        // must release the remaining, still-parked waiters immediately.
        nf.notify_all();
        const auto dl2 = Clock::now() + std::chrono::milliseconds(1000);
        while(sh.awake.load(std::memory_order_acquire) < static_cast<int>(K) &&
              Clock::now() < dl2) {
          cpu_relax(64);
        }
        int got2 = sh.awake.load(std::memory_order_acquire);
        char buf[384];
        std::snprintf(buf, sizeof(buf),
          "round %d: notify_n(%zu) woke only %d of %zu fully parked waiters "
          "(no pre-waiters, no concurrent notifier); after a rescue "
          "notify_all() %d waiters were awake -> %d requested wakeups were "
          "never delivered",
          round, K, got, W, got2, static_cast<int>(K) - got);
        fail(buf);
      }

      sh.hold.store(g, std::memory_order_release);   // release the barrier
    }

    if(Clock::now() >= deadline) break;

    // ======================================================================
    // Phase B: contended strict ping-pong driven mostly by notify_n(), so a
    // failed CAS inside notify_n() turns into an observable lost wakeup.
    // ======================================================================
    const int PINGS = 128;
    for(int i = 0; i < PINGS; ++i) {

      rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;

      if((i & 15) == 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(60));
      }
      else {
        cpu_relax(rng & 63u);
      }

      sh.tasks.fetch_add(1, std::memory_order_seq_cst);

      switch(rng & 7u) {
        case 0:  nf.notify_one();                      break;
        case 1:  nf.notify_all();                      break;
        case 2:  nf.notify_n(1);                       break;
        case 3:  nf.notify_n(W - 1);                   break;
        default: nf.notify_n(1 + (rng % (W + 2)));     break;
      }

      ++produced;
      await(nf, sh, produced, round);

      if(Clock::now() >= deadline) break;
    }

    // small burst to mix pre-waiters and stacked waiters
    {
      long k = static_cast<long>(W) * 2;
      for(long i = 0; i < k; ++i) {
        sh.tasks.fetch_add(1, std::memory_order_seq_cst);
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
        nf.notify_n(1 + (rng % 3u));
        if((i & 3) == 0) cpu_relax(static_cast<unsigned>(i & 31));
      }
      produced += k;
      await(nf, sh, produced, round);
    }

    if(nf.num_waiters() > W) {
      fail("num_waiters() exceeds the number of waiters in the notifier");
    }
  }

  // ---- shutdown -----------------------------------------------------------
  sh.hold.store(~uint64_t(0) >> 1, std::memory_order_release);
  sh.done.store(true, std::memory_order_release);
  nf.notify_all();

  const auto shutdown_deadline = Clock::now() + std::chrono::seconds(3);
  while(sh.exited.load(std::memory_order_acquire) < static_cast<int>(W)) {
    if(Clock::now() > shutdown_deadline) {
      fail("workers did not observe shutdown: waiters remain parked after notify_all");
    }
    nf.notify_all();   // defensive re-notify (not a bug detector)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  for(auto& t : ts) t.join();

  if(sh.consumed.load() != produced || sh.tasks.load() != 0) {
    fail("item accounting mismatch at shutdown");
  }

  std::fprintf(stderr, "no bug found: %d rounds, %ld items, %zu waiters\n",
               round, produced, W);
  return 0;
}

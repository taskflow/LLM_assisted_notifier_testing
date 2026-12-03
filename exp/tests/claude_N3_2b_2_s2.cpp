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
  alignas(64) std::atomic<long> tasks    {0};   // the wait predicate: pending items
  alignas(64) std::atomic<long> consumed {0};   // items actually taken by workers
  alignas(64) std::atomic<int>  exited   {0};
  alignas(64) std::atomic<bool> done     {false};
};

// pop one item if there is any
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

// canonical waiter loop from the notifier's documentation
void worker(tf::NonblockingNotifier* nf, Shared* sh, size_t wid) {

  uint32_t rng = static_cast<uint32_t>(wid) * 2654435761u + 12345u;

  for(;;) {

    // drain whatever is available
    bool got = false;
    while(try_take(*sh)) {
      sh->consumed.fetch_add(1, std::memory_order_acq_rel);
      got = true;
    }
    if(got) continue;

    if(sh->done.load(std::memory_order_acquire)) break;

    nf->prepare_wait(wid);

    // Randomized delay: widens the window between publishing the intent to
    // wait and the predicate re-check / stack push / park.  Legal usage: the
    // protocol only requires the re-check to happen after prepare_wait().
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    if(rng & 3u) {
      cpu_relax(rng & 63u);
    }

    if(sh->tasks.load(std::memory_order_seq_cst) > 0 ||
       sh->done.load(std::memory_order_seq_cst)) {
      nf->cancel_wait(wid);
      continue;
    }

    nf->commit_wait(wid);   // parks until notified
  }

  sh->exited.fetch_add(1, std::memory_order_release);
}

// Wait until sh.consumed reaches `target`.  A correct notifier makes this
// happen in microseconds; anything else means a wakeup was dropped.
void await(tf::NonblockingNotifier& nf, Shared& sh, long target,
           const char* phase, int round) {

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
    if(now < spin_end) {
      cpu_relax(64);
      continue;
    }

    if(now > deadline) {
      // No progress for 3s while items are pending.  Try one rescue notify:
      // if that unblocks things, a wakeup was definitively lost.
      long stuck_at = sh.consumed.load(std::memory_order_acquire);
      nf.notify_all();
      const auto d2 = Clock::now() + std::chrono::seconds(2);
      for(;;) {
        if(sh.consumed.load(std::memory_order_acquire) == target) {
          char buf[256];
          std::snprintf(buf, sizeof(buf),
            "lost wakeup in round %d (%s): %ld of %ld items pending with all "
            "waiters parked for 3s; progress only resumed after an extra notify_all",
            round, phase, target - stuck_at, target);
          fail(buf);
        }
        if(Clock::now() > d2) {
          char buf[256];
          std::snprintf(buf, sizeof(buf),
            "deadlock in round %d (%s): %ld of %ld items still unconsumed 5s "
            "after notification, even after an extra notify_all",
            round, phase, target - sh.consumed.load(std::memory_order_acquire), target);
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

  // deliberate oversubscription: threads get descheduled inside the race window
  size_t W = static_cast<size_t>(hw) * 2;
  if(W < 4)  W = 4;
  if(W > 16) W = 16;

  Shared sh;                                   // locals of main: never destroyed by exit()
  tf::NonblockingNotifier nf(W);

  std::vector<std::thread> ts;
  ts.reserve(W);
  for(size_t i = 0; i < W; ++i) {
    ts.emplace_back(worker, &nf, &sh, i);
  }

  const int  PINGS = 512;                      // ping-pong iterations per round
  const auto t_begin         = Clock::now();
  const auto stress_deadline = t_begin + std::chrono::milliseconds(13000);

  long produced = 0;
  int  round    = 0;

  while(Clock::now() < stress_deadline) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    // ---- phase 1: strict ping-pong, one wakeup per item -------------------
    for(int i = 0; i < PINGS; ++i) {
      if((i & 15) == 0) {
        // let every worker reach a deep park
        std::this_thread::sleep_for(std::chrono::microseconds(60));
      }
      else {
        // sweep the notification instant across the waiter's window
        cpu_relax(static_cast<unsigned>(i & 63));
      }
      sh.tasks.fetch_add(1, std::memory_order_seq_cst);
      nf.notify_one();
      ++produced;
      await(nf, sh, produced, "ping-pong/notify_one", round);

      if(Clock::now() >= stress_deadline) break;
    }

    // ---- phase 2: burst, mixes prewaiters and stacked waiters -------------
    {
      long k = static_cast<long>(W) * 4;
      for(long i = 0; i < k; ++i) {
        sh.tasks.fetch_add(1, std::memory_order_seq_cst);
        nf.notify_one();
        if((i & 3) == 0) cpu_relax(static_cast<unsigned>(i & 31));
      }
      produced += k;
      await(nf, sh, produced, "burst/notify_one", round);
    }

    // ---- phase 3: everyone parked, single notify_all ----------------------
    {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      long k = static_cast<long>(W);
      sh.tasks.fetch_add(k, std::memory_order_seq_cst);
      nf.notify_all();
      produced += k;
      await(nf, sh, produced, "batch/notify_all", round);
    }

    // cheap sanity check on the notifier's bookkeeping
    if(nf.num_waiters() > W) {
      fail("num_waiters() exceeds the number of waiters in the notifier");
    }
  }

  // ---- shutdown: never block forever in join() ----------------------------
  sh.done.store(true, std::memory_order_release);
  nf.notify_all();

  const auto shutdown_deadline = Clock::now() + std::chrono::seconds(2);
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

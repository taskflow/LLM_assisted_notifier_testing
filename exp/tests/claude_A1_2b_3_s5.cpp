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
// Test: interleave a notification into the window between prepare_wait() and
// commit_wait().
//
// Protocol under test (documented usage of AtomicNotifier):
//
//   waiter:                              notifier:
//     if(pred) return;                     pred = 1;
//     ec.prepare_wait(i);                  ec.notify_one();
//     if(pred) { ec.cancel_wait(i); return; }
//     ec.commit_wait(i);
//
// The Dekker-style argument guarantees that at least one of the two sides sees
// the other's store:
//   * either the waiter observes pred==1 and cancels, or
//   * the notifier observes the registered waiter count and bumps the epoch,
//     which makes commit_wait() return immediately.
// Hence, with a single waiter, the invariant
//
//     notifier saw 0 waiters  =>  waiter did NOT enter commit_wait
//
// must hold, and the waiter can never block forever. Both facts are checked.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

// small, non-optimizable busy delay (thread-local storage, no false sharing)
inline void spin_delay(unsigned n) {
  volatile unsigned s = 0;
  for(unsigned i = 0; i < n; ++i) { s = s + 1; }
}

struct Ctx {
  tf::AtomicNotifier ec;

  std::atomic<unsigned> pred{0};     // user predicate (relaxed, as in taskflow)
  std::atomic<unsigned> hint{0};     // "waiter is inside the window" hint
  std::atomic<uint64_t> gate{0};     // iteration barrier
  std::atomic<uint64_t> wdone{0};    // waiter finished iteration i
  std::atomic<int>      wstate{0};   // 0=early exit, 1=cancel_wait, 2=commit_wait
  std::atomic<bool>     violation{false};
  std::atomic<bool>     abort_flag{false};
  std::atomic<int>      exited{0};

  Ctx() : ec(1) {}
};

// returns false if aborted
inline bool wait_for(const std::atomic<uint64_t>& v, uint64_t want, Ctx& c) {
  unsigned s = 0;
  while(v.load(std::memory_order_acquire) != want) {
    if(c.abort_flag.load(std::memory_order_relaxed)) return false;
    if(++s > 2000) { s = 0; std::this_thread::yield(); }
  }
  return true;
}

void waiter_loop(Ctx& c, uint64_t N, uint64_t seed) {
  uint64_t rng = seed | 1ULL;
  for(uint64_t i = 0; i < N; ++i) {
    if(!wait_for(c.gate, i, c)) return;

    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    const bool targeted = (i & 1u) != 0;

    c.wstate.store(0, std::memory_order_relaxed);

    if(!targeted) {
      spin_delay(static_cast<unsigned>((rng >> 33) % 48u));
    }

    if(c.pred.load(std::memory_order_relaxed) == 0) {
      c.ec.prepare_wait(0);
      if(targeted) {
        // let the notifier fire precisely inside the prepare/commit window
        c.hint.store(1, std::memory_order_relaxed);
      }
      if(c.pred.load(std::memory_order_relaxed)) {
        c.wstate.store(1, std::memory_order_relaxed);
        c.ec.cancel_wait(0);
      }
      else {
        c.wstate.store(2, std::memory_order_relaxed);
        c.ec.commit_wait(0);   // must not block forever
      }
    }

    c.wdone.store(i + 1, std::memory_order_release);
  }
}

void notifier_loop(Ctx& c, uint64_t N, uint64_t seed) {
  uint64_t rng = seed | 1ULL;
  for(uint64_t i = 0; i < N; ++i) {
    if(!wait_for(c.gate, i, c)) return;

    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
    const bool targeted = (i & 1u) != 0;

    if(targeted) {
      unsigned k = 0;
      while(c.hint.load(std::memory_order_relaxed) == 0) {
        if(c.abort_flag.load(std::memory_order_relaxed)) return;
        if(++k > 200000u) { k = 0; std::this_thread::yield(); }
        if(k == 0 && c.wdone.load(std::memory_order_acquire) == i + 1) break;
      }
    }
    else {
      spin_delay(static_cast<unsigned>((rng >> 33) % 64u));
    }

    // ---- notifying side of the Dekker protocol ----
    c.pred.store(1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const size_t seen = c.ec.num_waiters();   // what notify_one() will see
    c.ec.notify_one();

    if(!wait_for(c.wdone, i + 1, c)) return;

    const int ws = c.wstate.load(std::memory_order_relaxed);
    if(seen == 0 && ws == 2) {
      // The notifier observed no waiter *and* the waiter did not observe the
      // predicate: both sides missed each other -> the wakeup is lost.
      c.violation.store(true, std::memory_order_release);
    }

    c.pred.store(0, std::memory_order_relaxed);
    c.hint.store(0, std::memory_order_relaxed);
    c.gate.store(i + 1, std::memory_order_release);
  }
}

void waiter_main(Ctx& c, uint64_t N, uint64_t seed) {
  waiter_loop(c, N, seed);
  c.exited.fetch_add(1, std::memory_order_release);
}

void notifier_main(Ctx& c, uint64_t N, uint64_t seed) {
  notifier_loop(c, N, seed);
  c.exited.fetch_add(1, std::memory_order_release);
}

} // namespace

int main() {

  const auto t_start  = clk::now();
  const auto deadline = t_start + std::chrono::seconds(17);
  const auto stall_limit = std::chrono::seconds(4);

  const uint64_t N = 20000;         // prepare/commit races per round
  const int MAX_ROUNDS = 400;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    if(clk::now() >= deadline) break;

    std::fprintf(stderr, "ROUND %d\n", round);

    Ctx c;
    std::thread tw(waiter_main,   std::ref(c), N,
                   0x12345678ULL * static_cast<uint64_t>(round) + 1ULL);
    std::thread tn(notifier_main, std::ref(c), N,
                   0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(round) + 7ULL);

    bool stalled = false, timeup = false;
    uint64_t last = 0;
    auto tlast = clk::now();

    for(;;) {
      const uint64_t g = c.gate.load(std::memory_order_acquire);
      if(g >= N) break;
      const auto now = clk::now();
      if(g != last) { last = g; tlast = now; }
      else if(now - tlast > stall_limit) { stalled = true; break; }
      if(now >= deadline) { timeup = true; break; }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    if(stalled || timeup) {
      // Unstick a (possibly) parked waiter so that we never hang the harness.
      c.abort_flag.store(true, std::memory_order_relaxed);
      for(int k = 0; k < 300 && c.exited.load(std::memory_order_acquire) < 2; ++k) {
        c.pred.store(1, std::memory_order_relaxed);
        c.ec.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }

      const bool alive = (c.exited.load(std::memory_order_acquire) < 2);

      if(stalled) {
        if(alive) { tw.detach(); tn.detach(); }
        else      { tw.join();   tn.join();   }
        if(c.violation.load(std::memory_order_acquire)) {
          fail("lost wakeup: notify_one() saw no waiter while the waiter, "
               "already past prepare_wait(), did not see the predicate and "
               "entered commit_wait()");
        }
        fail("waiter blocked forever in commit_wait(): a notify_one() issued "
             "in the prepare_wait/commit_wait window did not wake it");
      }

      // out of time: shut down quietly
      if(alive) {
        std::exit(0);   // detached threads still reference the stack context
      }
      tw.join();
      tn.join();
      if(c.violation.load(std::memory_order_acquire)) {
        fail("lost wakeup detected: notifier saw 0 waiters while the waiter "
             "committed to waiting");
      }
      break;
    }

    tw.join();
    tn.join();

    if(c.violation.load(std::memory_order_acquire)) {
      fail("lost wakeup detected: notifier saw 0 waiters while the waiter "
           "committed to waiting (prepare_wait/commit_wait window)");
    }
    if(c.ec.num_waiters() != 0) {
      fail("waiter count is non-zero after all waiters completed "
           "(prepare/cancel/commit accounting is broken)");
    }
  }

  return 0;
}

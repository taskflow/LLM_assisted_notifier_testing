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
// This test targets the two-phase wait protocol window:
//
//     prepare_wait(wid)   <-- waiter publishes its intent to wait
//        ... window ...   <-- a notifier fires exactly here
//     commit_wait(wid)    <-- waiter parks
//
// Contract of the notifier: a notification issued *after* prepare_wait() has
// been performed must never be lost.  The waiter must therefore either
//   (a) return early from commit_wait() because the epoch already moved, or
//   (b) get pushed on the stack and be unparked by the notifier.
//
// The test issues notifications strictly inside that window (the notifier
// thread only starts notifying after it observed the waiter's "prepared" flag)
// and checks that every commit_wait() returns.  A lost wakeup shows up as a
// waiter that never comes back (detected with a bounded timeout).
// ---------------------------------------------------------------------------

#include <random>

namespace {

constexpr int  W            = 4;       // number of waiters used per round
constexpr int  MAX_ROUNDS   = 300;
constexpr int  PHASE_TMO_MS = 2500;    // per-phase bound (only hit on a bug)
constexpr int  GLOBAL_CAP_S = 14;      // overall wall-clock cap

inline void cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline void spin(unsigned n) {
  volatile unsigned x = 0;
  for (unsigned i = 0; i < n; ++i) { x = x + 1; cpu_pause(); }
}

inline void wait_flag(std::atomic<unsigned>& f) {
  unsigned k = 0;
  while (f.load(std::memory_order_acquire) == 0) {
    if ((++k & 1023u) == 0) std::this_thread::yield();
    else                    cpu_pause();
  }
}

inline void wait_or_fail(std::atomic<int>& counter, int target, const char* why) {
  auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(PHASE_TMO_MS);
  while (counter.load(std::memory_order_acquire) < target) {
    if (std::chrono::steady_clock::now() > dl) fail(why);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

} // namespace

int main() {

  std::mt19937 rng(20240607u);
  auto t0 = std::chrono::steady_clock::now();

  for (int r = 0; r < MAX_ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(GLOBAL_CAP_S)) {
      break;
    }

    // intentionally leaked: on a buggy implementation we may exit while
    // threads are still parked, and we do not want a destructor assertion to
    // mask the real (reported) reason.
    tf::NonblockingNotifier* nf = new tf::NonblockingNotifier(W + 1);

    std::vector<std::thread> ths;

    // ------------------------------------------------------------------
    // Phase 1: notification delivered strictly inside the
    //          prepare_wait -> commit_wait window.
    //
    //   mode 0 : one notify_one() per waiter (each after that waiter armed)
    //   mode 1 : a single notify_all() after every waiter armed
    //   mode 2 : a single notify_n(W)  after every waiter armed
    //   mode 3 : one notify_n(1) per waiter
    //
    // In every mode each registered waiter is guaranteed to be consumed by
    // exactly one notification, hence all commit_wait() calls must return.
    // ------------------------------------------------------------------
    const int mode = r % 4;

    std::atomic<unsigned> ready[W];
    unsigned pre[W], win[W];
    for (int i = 0; i < W; ++i) {
      ready[i].store(0, std::memory_order_relaxed);
      pre[i] = rng() % 97;      // jitter before entering the protocol
      win[i] = rng() % 521;     // width of the prepare/commit window
    }
    const unsigned ndelay = rng() % 211;

    std::atomic<int>  finished{0};
    std::atomic<bool> start{false};

    for (int i = 0; i < W; ++i) {
      ths.emplace_back([&, i] {
        while (!start.load(std::memory_order_acquire)) cpu_pause();
        spin(pre[i]);
        nf->prepare_wait(i);
        ready[i].store(1, std::memory_order_release);   // we are inside the window
        spin(win[i]);                                   // widen the window
        nf->commit_wait(i);                             // must not be lost
        finished.fetch_add(1, std::memory_order_release);
      });
    }

    ths.emplace_back([&] {
      while (!start.load(std::memory_order_acquire)) cpu_pause();
      switch (mode) {
        case 0:
          for (int i = 0; i < W; ++i) {
            wait_flag(ready[i]);
            spin(ndelay);
            nf->notify_one();
          }
          break;
        case 1:
          for (int i = 0; i < W; ++i) wait_flag(ready[i]);
          spin(ndelay);
          nf->notify_all();
          break;
        case 2:
          for (int i = 0; i < W; ++i) wait_flag(ready[i]);
          spin(ndelay);
          nf->notify_n(W);          // W < capacity of this notifier (W+1)
          break;
        default:
          for (int i = 0; i < W; ++i) {
            wait_flag(ready[i]);
            spin(ndelay);
            nf->notify_n(1);
          }
          break;
      }
    });

    start.store(true, std::memory_order_release);

    wait_or_fail(finished, W,
      "lost wakeup: commit_wait() never returned although a notification was "
      "issued after prepare_wait() (prepare_wait/commit_wait window)");

    for (auto& t : ths) t.join();
    ths.clear();

    if (nf->num_waiters() != 0) {
      fail("waiter still registered as parked after every notification was delivered");
    }

    // ------------------------------------------------------------------
    // Phase 2: same window, but the waiters abandon the protocol with
    // cancel_wait() while notifications race with them.  Every prepare_wait()
    // must be resolved exactly once (either by the notifier or by the
    // cancel), otherwise the internal pre-waiter accounting is corrupted --
    // which phase 3 then detects.
    // ------------------------------------------------------------------
    std::atomic<unsigned> ready2[W];
    unsigned win2[W];
    for (int i = 0; i < W; ++i) {
      ready2[i].store(0, std::memory_order_relaxed);
      win2[i] = rng() % 373;
    }
    const int knotify = static_cast<int>(rng() % (W + 1));

    std::atomic<int>  finished2{0};
    std::atomic<bool> start2{false};

    for (int i = 0; i < W; ++i) {
      ths.emplace_back([&, i] {
        while (!start2.load(std::memory_order_acquire)) cpu_pause();
        nf->prepare_wait(i);
        ready2[i].store(1, std::memory_order_release);
        spin(win2[i]);
        nf->cancel_wait(i);
        finished2.fetch_add(1, std::memory_order_release);
      });
    }
    ths.emplace_back([&] {
      while (!start2.load(std::memory_order_acquire)) cpu_pause();
      for (int k = 0; k < knotify; ++k) {
        wait_flag(ready2[k]);
        nf->notify_one();
      }
    });

    start2.store(true, std::memory_order_release);

    wait_or_fail(finished2, W,
      "cancel_wait() never returned while a notification raced inside the "
      "prepare_wait/cancel_wait window");

    for (auto& t : ths) t.join();
    ths.clear();

    if (nf->num_waiters() != 0) {
      fail("waiter reported as parked although only cancel_wait() was used");
    }

    // ------------------------------------------------------------------
    // Phase 3: single-waiter consistency probe.  If phases 1/2 left a stale
    // pre-waiter (or a stale stack entry) behind, this notification will be
    // absorbed by the phantom instead of the real waiter and the waiter will
    // hang.  On a correct implementation this always completes.
    // ------------------------------------------------------------------
    const unsigned win3 = rng() % 641;
    std::atomic<unsigned> ready3{0};
    std::atomic<int>      finished3{0};

    std::thread t3([&] {
      nf->prepare_wait(0);
      ready3.store(1, std::memory_order_release);
      spin(win3);
      nf->commit_wait(0);
      finished3.fetch_add(1, std::memory_order_release);
    });

    wait_flag(ready3);
    nf->notify_one();

    wait_or_fail(finished3, 1,
      "notification issued inside the prepare_wait/commit_wait window was not "
      "delivered (lost wakeup or corrupted pre-waiter state carried over)");

    t3.join();

    if (nf->num_waiters() != 0) {
      fail("notifier still reports parked waiters at the end of the round");
    }
  }

  return 0;
}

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
// Lost-wakeup stress test for tf::AtomicNotifier
//
//  * every round drives all N worker threads into the *committed* waiter
//    state (prepare_wait -> predicate check fails -> commit_wait) before the
//    main thread performs any notification,
//  * every blocking wait done by the main thread is bounded by a timeout, so
//    a lost wakeup shows up as a detected deadlock instead of a hang,
//  * the number of threads that actually return from commit_wait is checked
//    exactly (0 before the notification, N after it), and the internal waiter
//    bookkeeping is required to return to 0 after every round.
//
// Round modes (cycled):
//   0 : all N committed, then a single notify_all()   -> exactly N wakeups
//   1 : racy phase, predicate + notify_all() fired while the workers are
//       still entering the wait protocol -> nobody may be left blocked
//   2 : all N committed, then N x notify_one()        -> exactly N wakeups
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>

namespace {

using Clock = std::chrono::steady_clock;

inline void cpu_relax() {
#if defined(__i386__) || defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline void spin(unsigned n) {
  for(unsigned i = 0; i < n; ++i) cpu_relax();
}

struct Shared {
  tf::AtomicNotifier* ec {nullptr};
  int  N {0};
  std::atomic<unsigned> round {0};   // round ticket
  std::atomic<int>      mode  {0};   // round mode
  std::atomic<int>      committed {0};  // #threads about to call commit_wait
  std::atomic<int>      woken {0};      // #threads returned from commit_wait
  std::atomic<int>      done  {0};      // #threads finished the round
  std::atomic<int>      pred  {0};      // user predicate for this round
  std::atomic<int>      stop  {0};
};

Shared* g = nullptr;   // heap allocated on purpose; never touched after exit()

char msgbuf[512];

// bounded polling wait; returns true if the counter reached the target
bool poll_until(std::atomic<int>& c, int target, int ms) {
  const auto t0 = Clock::now();
  for(;;) {
    if(c.load(std::memory_order_acquire) >= target) return true;
    if(Clock::now() - t0 >= std::chrono::milliseconds(ms)) {
      return c.load(std::memory_order_acquire) >= target;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

void worker(int id) {

  unsigned seen = 0;
  uint32_t rng  = 2463534242u + 7919u * static_cast<uint32_t>(id + 1);

  for(;;) {

    // ---- wait for the next round -------------------------------------
    unsigned r = g->round.load(std::memory_order_acquire);
    while(r == seen) {
      g->round.wait(seen, std::memory_order_acquire);
      r = g->round.load(std::memory_order_acquire);
    }
    seen = r;

    if(g->stop.load(std::memory_order_acquire)) return;

    const int mode = g->mode.load(std::memory_order_relaxed);

    if(mode == 1) {                 // spread the arrival times in racy rounds
      rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
      spin(rng & 1023u);
    }

    // ---- canonical notifier wait protocol -----------------------------
    g->ec->prepare_wait(static_cast<size_t>(id));
    if(g->pred.load(std::memory_order_seq_cst) != 0) {
      g->ec->cancel_wait(static_cast<size_t>(id));
    }
    else {
      // committed waiter: from here on only a notification may release us
      g->committed.fetch_add(1, std::memory_order_acq_rel);
      g->ec->commit_wait(static_cast<size_t>(id));
      g->woken.fetch_add(1, std::memory_order_acq_rel);
    }
    g->done.fetch_add(1, std::memory_order_acq_rel);
  }
}

} // namespace

int main() {

  const unsigned hc = std::thread::hardware_concurrency();
  const int N = static_cast<int>(std::min<unsigned>(8u, std::max<unsigned>(4u, hc)));

  g      = new Shared();
  g->N   = N;
  g->ec  = new tf::AtomicNotifier(static_cast<size_t>(N));

  std::vector<std::thread> ts;
  ts.reserve(static_cast<size_t>(N));
  for(int i = 0; i < N; ++i) ts.emplace_back(worker, i);

  const auto  t_start  = Clock::now();
  const auto  budget   = std::chrono::seconds(15);   // self-imposed time bound
  const int   TIMEOUT  = 4000;                       // ms per blocking check
  const int   ROUNDS   = 1500;

  uint32_t mrng = 88675123u;
  int r = 0;

  for(; r < ROUNDS; ++r) {

    if(Clock::now() - t_start > budget) break;

    std::fprintf(stderr, "ROUND %d\n", r);

    const int mode = r % 3;

    g->committed.store(0, std::memory_order_relaxed);
    g->woken.store(0, std::memory_order_relaxed);
    g->done.store(0, std::memory_order_relaxed);
    g->pred.store(0, std::memory_order_relaxed);
    g->mode.store(mode, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    g->round.fetch_add(1, std::memory_order_release);
    g->round.notify_all();

    if(mode == 0 || mode == 2) {

      // (1) force *every* thread into the committed waiter state
      if(!poll_until(g->committed, N, TIMEOUT)) {
        std::snprintf(msgbuf, sizeof(msgbuf),
          "round %d: only %d/%d threads reached the committed wait state "
          "within %d ms", r, g->committed.load(), N, TIMEOUT);
        fail(msgbuf);
      }

      // let them actually block inside commit_wait
      std::this_thread::sleep_for(std::chrono::milliseconds(2));

      // (3a) nobody may leave commit_wait before a notification happened
      if(g->woken.load(std::memory_order_acquire) != 0 ||
         g->done.load(std::memory_order_acquire)  != 0) {
        std::snprintf(msgbuf, sizeof(msgbuf),
          "round %d: %d thread(s) returned from commit_wait before any "
          "notification was issued", r, g->woken.load());
        fail(msgbuf);
      }

      // notify
      g->pred.store(1, std::memory_order_seq_cst);
      if(mode == 0) {
        g->ec->notify_all();
      }
      else {
        for(int k = 0; k < N; ++k) g->ec->notify_one();
      }

      // (2) bounded wait -> a lost wakeup becomes a detected deadlock
      if(!poll_until(g->done, N, TIMEOUT)) {
        std::snprintf(msgbuf, sizeof(msgbuf),
          "round %d (%s): lost wakeup - only %d/%d committed waiters woke up "
          "within %d ms", r, (mode == 0 ? "notify_all" : "N x notify_one"),
          g->woken.load(), N, TIMEOUT);
        fail(msgbuf);
      }

      // (3b) exactly the expected number of threads must have woken up
      if(g->woken.load(std::memory_order_acquire) != N) {
        std::snprintf(msgbuf, sizeof(msgbuf),
          "round %d: expected exactly %d wakeups, observed %d",
          r, N, g->woken.load());
        fail(msgbuf);
      }
    }
    else {

      // racy round: hit the prepare_wait / notify window
      mrng ^= mrng << 13; mrng ^= mrng >> 17; mrng ^= mrng << 5;
      spin(mrng & 4095u);

      g->pred.store(1, std::memory_order_seq_cst);
      g->ec->notify_all();

      if(!poll_until(g->done, N, TIMEOUT)) {
        std::snprintf(msgbuf, sizeof(msgbuf),
          "round %d (racy): lost wakeup - %d/%d threads still blocked in the "
          "wait protocol after %d ms (predicate was set before notify_all)",
          r, g->done.load(), N, TIMEOUT);
        fail(msgbuf);
      }
    }

    // the notifier must not keep stale waiters registered
    const size_t nw = g->ec->num_waiters();
    if(nw != 0) {
      std::snprintf(msgbuf, sizeof(msgbuf),
        "round %d: internal waiter count is %zu after all %d threads left the "
        "wait protocol (stale waiter bookkeeping)", r, nw, N);
      fail(msgbuf);
    }
  }

  // ---- shutdown -------------------------------------------------------
  g->stop.store(1, std::memory_order_release);
  g->round.fetch_add(1, std::memory_order_release);
  g->round.notify_all();
  for(auto& t : ts) t.join();

  if(g->ec->num_waiters() != 0) {
    fail("waiter count non-zero at shutdown");
  }

  delete g->ec;   // exercises the internal assertion as well

  std::fprintf(stderr, "OK: %d rounds with %d threads, no lost wakeup\n", r, N);
  return 0;
}

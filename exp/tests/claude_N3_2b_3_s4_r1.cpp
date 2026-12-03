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

using clk = std::chrono::steady_clock;
static clk::time_point g_deadline;

static const int TMO = 2500;        // ms for every wake-up check

static inline void spin_n(unsigned n) { for(volatile unsigned i = 0; i < n; ++i) { } }

template <typename P>
static bool spin_until(P p, int ms) {
  const auto stop = clk::now() + std::chrono::milliseconds(ms);
  for(unsigned n = 0;; ++n) {
    if(p()) return true;
    if((n & 255u) == 255u) {
      if(clk::now() > stop) return p();
      std::this_thread::yield();
    }
  }
}

// ---------------------------------------------------------------------------
// shared waiter pool
// ---------------------------------------------------------------------------
//
// role 0 : prepare_wait + commit_wait immediately  -> becomes a *parked* waiter
// role 1 : prepare_wait, then hold inside the window until go==1, then commit
// role 2 : completely unsynchronized race (random delays inside the window)

struct Ctx {
  tf::NonblockingNotifier* nt;
  size_t K;
  std::vector<std::atomic<unsigned>> wgen;
  std::vector<std::atomic<int>>      wrole;
  std::vector<std::atomic<unsigned>> wdelay;
  std::atomic<int> pred  {0};
  std::atomic<int> done  {0};
  std::atomic<int> inwin {0};
  std::atomic<int> go    {0};
  std::atomic<int> quit  {0};
  Ctx(tf::NonblockingNotifier* n, size_t k)
    : nt(n), K(k), wgen(k), wrole(k), wdelay(k) {}
};

static void waiter_fn(Ctx* C, size_t wid) {

  unsigned mygen = 0;

  for(;;) {

    // wait for my next ticket (or shutdown)
    for(unsigned n = 0;; ++n) {
      if(C->quit.load(std::memory_order_acquire)) return;
      unsigned g = C->wgen[wid].load(std::memory_order_acquire);
      if(g != mygen) { mygen = g; break; }
      if(n > 4096u)              std::this_thread::sleep_for(std::chrono::microseconds(50));
      else if((n & 63u) == 63u)  std::this_thread::yield();
    }

    const int      role = C->wrole[wid].load(std::memory_order_relaxed);
    const unsigned d    = C->wdelay[wid].load(std::memory_order_relaxed);

    bool participate = true;
    if(role == 2 && C->pred.load(std::memory_order_seq_cst) != 0) {
      participate = false;                 // fast path, no wait at all
    }

    if(participate) {

      C->nt->prepare_wait(wid);

      if(role == 2) spin_n(d & 63u);       // slide the notification around

      if(C->pred.load(std::memory_order_seq_cst) != 0) {
        C->nt->cancel_wait(wid);
      }
      else {
        if(role == 1) {
          C->inwin.fetch_add(1, std::memory_order_release);
          for(unsigned n = 0; C->go.load(std::memory_order_acquire) == 0; ++n) {
            if((n & 63u) == 63u) std::this_thread::yield();
          }
        }
        if(role == 2) spin_n((d >> 6) & 255u);

        C->nt->commit_wait(wid);           // may really park on the stack

        // the predicate is always published before any notification
        if(!spin_until([&]{ return C->pred.load(std::memory_order_seq_cst) != 0; }, 3000)) {
          fail("commit_wait() returned although no notification had been issued");
        }
      }
    }

    C->done.fetch_add(1, std::memory_order_release);
  }
}

// ---------------------------------------------------------------------------
// a second, concurrent notifier thread (makes the CAS loops actually retry)
// ---------------------------------------------------------------------------

struct Helper {
  tf::NonblockingNotifier* nt {nullptr};
  std::atomic<unsigned> gen   {0};
  std::atomic<unsigned> ack   {0};
  std::atomic<size_t>   count {0};
  std::atomic<size_t>   M     {1};
  std::atomic<int>      quit  {0};
};

static void helper_fn(Helper* H) {
  unsigned mygen = 0;
  for(;;) {
    for(unsigned n = 0;; ++n) {
      if(H->quit.load(std::memory_order_acquire)) return;
      unsigned g = H->gen.load(std::memory_order_acquire);
      if(g != mygen) { mygen = g; break; }
      if(n > 4096u)              std::this_thread::sleep_for(std::chrono::microseconds(50));
      else if((n & 63u) == 63u)  std::this_thread::yield();
    }
    size_t c = H->count.load(std::memory_order_relaxed);
    size_t m = H->M.load(std::memory_order_relaxed);
    for(size_t i = 0; i < c; ++i) H->nt->notify_n(m);
    H->ack.fetch_add(1, std::memory_order_release);
  }
}

// ---------------------------------------------------------------------------

enum NKind { NK_ALL = 0, NK_ONE_EACH, NK_N1_EACH, NK_N };

// issues >= min(M,n) wake-up credits; returns the guaranteed number of wakeups
static size_t do_notify(tf::NonblockingNotifier& nt, int kind, size_t n, size_t M) {
  switch(kind) {
    case NK_ALL:      nt.notify_all();                                 return n;
    case NK_ONE_EACH: for(size_t i = 0; i < n; ++i) nt.notify_one();   return n;
    case NK_N1_EACH:  for(size_t i = 0; i < n; ++i) nt.notify_n(1);    return n;
    default:          nt.notify_n(M);                     return (M < n ? M : n);
  }
}

static void reset_round(Ctx& C) {
  C.pred.store(0, std::memory_order_relaxed);
  C.done.store(0, std::memory_order_relaxed);
  C.inwin.store(0, std::memory_order_relaxed);
  C.go.store(0, std::memory_order_relaxed);
}

static void bump(Ctx& C, size_t b, size_t e) {
  for(size_t i = b; i < e; ++i) C.wgen[i].fetch_add(1, std::memory_order_release);
}

// ---- phase 1: fan-out out of a *full* committed-waiter stack ---------------

static void phase_parked(Ctx& C, size_t n, int kind, size_t M, const char* name) {

  auto& nt = *C.nt;

  reset_round(C);
  for(size_t i = 0; i < n; ++i) C.wrole[i].store(0, std::memory_order_relaxed);
  bump(C, 0, n);

  if(!spin_until([&]{ return nt.num_waiters() == n; }, TMO)) {
    std::fprintf(stderr, "[%s] only %zu/%zu waiters parked\n", name, nt.num_waiters(), n);
    fail("waiters never became committed waiters (commit_wait lost them)");
  }

  C.pred.store(1, std::memory_order_seq_cst);
  size_t expect = do_notify(nt, kind, n, M);

  if(!spin_until([&]{ return (size_t)C.done.load(std::memory_order_acquire) >= expect; }, TMO)) {
    std::fprintf(stderr, "[%s] woke %d of %zu requested (n=%zu, still parked=%zu)\n",
                 name, C.done.load(), expect, n, nt.num_waiters());
    fail("lost wake-up: the notification released fewer parked waiters than requested");
  }

  nt.notify_all();
  if(!spin_until([&]{ return (size_t)C.done.load(std::memory_order_acquire) == n; }, TMO)) {
    std::fprintf(stderr, "[%s] after notify_all only %d/%zu returned (parked=%zu)\n",
                 name, C.done.load(), n, nt.num_waiters());
    fail("lost wake-up: notify_all failed to release the remaining parked waiters");
  }

  if(nt.num_waiters() != 0) {
    fail("notifier still reports committed waiters although all waiters returned");
  }
}

// ---- phase 2: mixed state (parked waiters + waiters inside the window) -----

static void phase_mixed(Ctx& C, size_t n, size_t nPark, int kind, size_t M,
                        const char* name) {

  auto& nt = *C.nt;
  const size_t nWin = n - nPark;

  reset_round(C);
  for(size_t i = 0; i < nPark; ++i) C.wrole[i].store(0, std::memory_order_relaxed);
  for(size_t i = nPark; i < n; ++i) C.wrole[i].store(1, std::memory_order_relaxed);

  bump(C, 0, nPark);
  if(nPark && !spin_until([&]{ return nt.num_waiters() == nPark; }, TMO)) {
    std::fprintf(stderr, "[%s] only %zu/%zu waiters parked\n", name, nt.num_waiters(), nPark);
    fail("waiters never became committed waiters (commit_wait lost them)");
  }

  bump(C, nPark, n);
  if(nWin && !spin_until([&]{ return (size_t)C.inwin.load(std::memory_order_acquire) == nWin; }, TMO)) {
    std::fprintf(stderr, "[%s] only %d/%zu waiters inside the window\n",
                 name, C.inwin.load(), nWin);
    fail("waiter(s) never returned from prepare_wait()");
  }

  C.pred.store(1, std::memory_order_seq_cst);
  size_t expect = do_notify(nt, kind, n, M);
  C.go.store(1, std::memory_order_release);

  if(!spin_until([&]{ return (size_t)C.done.load(std::memory_order_acquire) >= expect; }, TMO)) {
    std::fprintf(stderr, "[%s] woke %d of %zu requested (parked=%zu/%zu, window=%zu)\n",
                 name, C.done.load(), expect, nt.num_waiters(), nPark, nWin);
    fail("lost wake-up: mixed pre-waiting/committed waiters were not all released");
  }

  nt.notify_all();
  if(!spin_until([&]{ return (size_t)C.done.load(std::memory_order_acquire) == n; }, TMO)) {
    std::fprintf(stderr, "[%s] after notify_all only %d/%zu returned (parked=%zu)\n",
                 name, C.done.load(), n, nt.num_waiters());
    fail("lost wake-up: notify_all failed to release the remaining waiters");
  }

  if(nt.num_waiters() != 0) {
    fail("notifier still reports committed waiters although all waiters returned");
  }
}

// ---- phase 3: unsynchronized race ------------------------------------------

static void phase_race(Ctx& C, size_t n, int kind, unsigned& rng, const char* name) {

  auto& nt = *C.nt;

  reset_round(C);
  C.go.store(1, std::memory_order_relaxed);
  for(size_t i = 0; i < n; ++i) {
    rng = rng * 1103515245u + 12345u;
    C.wdelay[i].store(rng >> 7, std::memory_order_relaxed);
    C.wrole[i].store(2, std::memory_order_relaxed);
  }
  bump(C, 0, n);

  rng = rng * 1103515245u + 12345u;
  spin_n((rng >> 9) & 1023u);

  C.pred.store(1, std::memory_order_seq_cst);
  do_notify(nt, kind, n, n);                  // n wake-up credits for n waiters

  if(!spin_until([&]{ return (size_t)C.done.load(std::memory_order_acquire) == n; }, TMO)) {
    std::fprintf(stderr, "[%s] only %d/%zu waiters came back (parked=%zu)\n",
                 name, C.done.load(), n, nt.num_waiters());
    fail("lost wake-up in the prepare_wait/commit_wait race window");
  }
  if(nt.num_waiters() != 0) {
    fail("notifier still reports committed waiters although all waiters returned");
  }
}

// ---- phase 4: two concurrent notifiers (forces CAS retries) ----------------

static void phase_conc(Ctx& C, Helper& H, size_t n,
                       size_t a, size_t Ma, size_t b, size_t Mb,
                       unsigned& rng, const char* name) {

  auto& nt = *C.nt;                           // credits: a*Ma + b*Mb >= n

  reset_round(C);
  C.go.store(1, std::memory_order_relaxed);
  for(size_t i = 0; i < n; ++i) {
    rng = rng * 1103515245u + 12345u;
    C.wdelay[i].store(rng >> 7, std::memory_order_relaxed);
    C.wrole[i].store(2, std::memory_order_relaxed);
  }
  bump(C, 0, n);

  rng = rng * 1103515245u + 12345u;
  spin_n((rng >> 9) & 511u);

  C.pred.store(1, std::memory_order_seq_cst);

  H.count.store(b, std::memory_order_relaxed);
  H.M.store(Mb, std::memory_order_relaxed);
  const unsigned target = H.ack.load(std::memory_order_acquire) + 1;
  H.gen.fetch_add(1, std::memory_order_release);

  for(size_t i = 0; i < a; ++i) nt.notify_n(Ma);

  if(!spin_until([&]{ return H.ack.load(std::memory_order_acquire) == target; }, TMO)) {
    fail("a notify_*() call never returned (notifier stuck)");
  }

  if(!spin_until([&]{ return (size_t)C.done.load(std::memory_order_acquire) == n; }, TMO)) {
    std::fprintf(stderr, "[%s] only %d/%zu waiters came back (parked=%zu)\n",
                 name, C.done.load(), n, nt.num_waiters());
    fail("lost wake-up with concurrent notifiers (a notification was dropped "
         "on a failed compare-exchange)");
  }
  if(nt.num_waiters() != 0) {
    fail("notifier still reports committed waiters although all waiters returned");
  }
}

// ---------------------------------------------------------------------------

int main() {

  g_deadline = clk::now() + std::chrono::seconds(16);

  const size_t CAP = 16;     // notifier capacity (> every N passed to notify_n)
  const size_t K   = 6;      // waiter threads

  tf::NonblockingNotifier nt(CAP);
  Ctx    C(&nt, K);
  Helper H; H.nt = &nt;

  std::vector<std::thread> ts;
  for(size_t i = 0; i < K; ++i) ts.emplace_back(waiter_fn, &C, i);
  std::thread hth(helper_fn, &H);

  unsigned rng = 0x9e3779b9u;
  int round = 0;

  while(clk::now() < g_deadline && round < 1000000) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    // (1) fan-out out of a full stack of parked waiters
    phase_parked(C, 4, NK_N,        4, "parked4/notify_n(4)");
    phase_parked(C, 6, NK_N,        6, "parked6/notify_n(6)");
    phase_parked(C, 6, NK_N,        3, "parked6/notify_n(3)");
    phase_parked(C, 3, NK_N,        2, "parked3/notify_n(2)");
    phase_parked(C, 6, NK_ALL,      0, "parked6/notify_all");
    phase_parked(C, 6, NK_ONE_EACH, 0, "parked6/6x notify_one");
    phase_parked(C, 6, NK_N1_EACH,  0, "parked6/6x notify_n(1)");
    if(clk::now() >= g_deadline) break;

    // (2) mixed pre-waiting + committed waiters
    phase_mixed(C, 6, 3, NK_N,        6, "mixed3+3/notify_n(6)");
    phase_mixed(C, 6, 2, NK_N,        4, "mixed2+4/notify_n(4)");
    phase_mixed(C, 6, 4, NK_N,        6, "mixed4+2/notify_n(6)");
    phase_mixed(C, 6, 0, NK_N,        6, "window6/notify_n(6)");
    phase_mixed(C, 4, 2, NK_ALL,      0, "mixed2+2/notify_all");
    phase_mixed(C, 4, 2, NK_ONE_EACH, 0, "mixed2+2/4x notify_one");
    if(clk::now() >= g_deadline) break;

    // (3) unsynchronized races
    {
      static const int kinds[4] = { NK_N, NK_N1_EACH, NK_ONE_EACH, NK_ALL };
      for(int i = 0; i < 8 && clk::now() < g_deadline; ++i) {
        size_t n = 2 + (size_t)(i % 5);                 // 2..6
        phase_race(C, n, kinds[(i + round) & 3], rng, "race");
      }
    }

    // (4) concurrent notifiers
    for(int i = 0; i < 4 && clk::now() < g_deadline; ++i) {
      switch((i + round) & 3) {
        case 0: phase_conc(C, H, 4, 2, 2, 2, 2, rng, "conc4: 2xN(2) || 2xN(2)"); break;
        case 1: phase_conc(C, H, 6, 3, 2, 3, 2, rng, "conc6: 3xN(2) || 3xN(2)"); break;
        case 2: phase_conc(C, H, 6, 6, 1, 6, 1, rng, "conc6: 6xN(1) || 6xN(1)"); break;
        default:phase_conc(C, H, 5, 1, 5, 2, 3, rng, "conc5: 1xN(5) || 2xN(3)"); break;
      }
    }
  }

  C.quit.store(1, std::memory_order_release);
  H.quit.store(1, std::memory_order_release);
  for(auto& t : ts) t.join();
  hth.join();

  std::fprintf(stderr, "no bug found after %d rounds\n", round);
  return 0;
}

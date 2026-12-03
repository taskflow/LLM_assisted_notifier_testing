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
// small utilities
// ---------------------------------------------------------------------------

using Clock = std::chrono::steady_clock;

static Clock::time_point g_t0;

static inline double since(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// backoff for "cold" waits (may sleep; used where latency does not matter)
struct Backoff {
  int n = 0;
  void operator()() {
    ++n;
    if(n < 64)       cpu_relax();
    else if(n < 256) std::this_thread::yield();
    else             std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
};

// backoff for the tight race handshake (never sleeps, but yields so that the
// test still makes progress on single-core machines)
struct HotBackoff {
  int n = 0;
  void operator()() {
    if(++n < 1024) cpu_relax();
    else { n = 0; std::this_thread::yield(); }
  }
};

static thread_local volatile unsigned g_spin_sink = 0;

// short, non-removable delay with ~single-cycle granularity
static inline void spin_delay(unsigned k) {
  for(unsigned i = 0; i < k; ++i) g_spin_sink = g_spin_sink + 1u;
}

// ---------------------------------------------------------------------------
// tunables (worst case runtime stays well below 25s)
// ---------------------------------------------------------------------------

static constexpr int    NW           = 8;     // waiters in the committed phase
static constexpr double TOTAL_BUDGET = 17.0;  // seconds of rounds
static constexpr double WAKE_TIMEOUT = 4.0;   // deadlock detection window
static constexpr double RACE_SLICE   = 0.12;  // seconds of racing per round

// ---------------------------------------------------------------------------
// Phase 1: every thread is forced into the *committed* waiter state, then we
//          notify and assert on the exact number of wakeups.
// ---------------------------------------------------------------------------

struct WaitCtx {
  tf::AtomicNotifier* nf = nullptr;
  std::atomic<int> committed{0};   // threads that passed the predicate check
  std::atomic<int> woken{0};       // threads that returned from the notifier
  std::atomic<int> cancelled{0};   // threads that took the cancel_wait path
  std::atomic<int> pred{0};        // the user predicate
};

static void waiter_body(WaitCtx* c, size_t idx) {
  c->nf->prepare_wait(idx);
  if(c->pred.load(std::memory_order_seq_cst) != 0) {   // cannot happen here
    c->nf->cancel_wait(idx);
    c->cancelled.fetch_add(1, std::memory_order_seq_cst);
    c->woken.fetch_add(1, std::memory_order_seq_cst);
    return;
  }
  c->committed.fetch_add(1, std::memory_order_seq_cst);
  c->nf->commit_wait(idx);                              // must block here
  c->woken.fetch_add(1, std::memory_order_seq_cst);
}

static void wait_ge(std::atomic<int>& v, int target, double timeout,
                    const char* msg) {
  auto t0 = Clock::now();
  Backoff bo;
  while(v.load(std::memory_order_seq_cst) < target) {
    if(since(t0) > timeout) fail(msg);
    bo();
  }
}

// use_all == true  -> notify_all(), expect exactly NW wakeups
// use_all == false -> NW/2 * notify_one(), expect at least NW/2 wakeups,
//                     then notify_all(), expect exactly NW in total
static void committed_round(bool use_all) {

  tf::AtomicNotifier nf(NW);
  WaitCtx c;
  c.nf = &nf;

  std::vector<std::thread> ts;
  ts.reserve(NW);
  for(size_t i = 0; i < (size_t)NW; ++i) ts.emplace_back(waiter_body, &c, i);

  // (1) force *all* threads into the committed waiter state -----------------
  auto t0 = Clock::now();
  Backoff bo;
  while(c.committed.load(std::memory_order_seq_cst) < NW ||
        nf.num_waiters() < (size_t)NW) {
    if(since(t0) > WAKE_TIMEOUT)
      fail("threads never reached the committed-waiter state");
    bo();
  }
  // let every thread actually park inside commit_wait
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  if(c.woken.load(std::memory_order_seq_cst) != 0)
    fail("commit_wait() returned before any notification was issued");
  if(nf.num_waiters() != (size_t)NW)
    fail("registered waiter count is wrong while all threads are committed");

  // (2) publish the predicate and notify ------------------------------------
  c.pred.store(1, std::memory_order_seq_cst);

  int expect_first;
  if(use_all) {
    expect_first = NW;
    nf.notify_all();
  }
  else {
    expect_first = NW / 2;
    for(int k = 0; k < expect_first; ++k) nf.notify_one();
  }

  // (3) timeout == deadlock detector, count == correctness check ------------
  wait_ge(c.woken, expect_first, WAKE_TIMEOUT,
          use_all
            ? "lost wakeup: notify_all() left committed waiters blocked"
            : "lost wakeup: notify_one() woke fewer committed waiters than "
              "the number of notifications issued");

  if(!use_all) {
    nf.notify_all();
    wait_ge(c.woken, NW, WAKE_TIMEOUT,
            "lost wakeup: notify_all() left the remaining committed waiters "
            "blocked");
  }

  for(auto& t : ts) t.join();

  if(c.woken.load() != NW)
    fail("wrong number of wakeups (expected exactly NW)");
  if(c.cancelled.load() != 0)
    fail("a waiter observed the predicate before it was published");
  if(nf.num_waiters() != 0)
    fail("waiter count was not restored to zero after all waiters woke up");
}

// ---------------------------------------------------------------------------
// Phase 2: tight Dekker race between exactly one waiter and one notifier.
//          This is legal usage (single waiter => notify_one is enough), so a
//          correct notifier can never deadlock here.
// ---------------------------------------------------------------------------

struct RaceCtx {
  tf::AtomicNotifier* nf = nullptr;
  alignas(64) std::atomic<unsigned> pred{0};
  std::atomic<unsigned> noise{0};        // deliberately on pred's cache line
  alignas(64) std::atomic<unsigned> turn{0};
  alignas(64) std::atomic<unsigned> ack{0};
  alignas(64) std::atomic<int>      stop{0};
};

static void race_waiter(RaceCtx* c) {
  unsigned t = 0;
  HotBackoff bo;
  for(;;) {
    ++t;
    while(c->turn.load(std::memory_order_acquire) != t) {
      if(c->stop.load(std::memory_order_relaxed)) return;
      bo();
    }
    // canonical notifier usage
    if(c->pred.load(std::memory_order_relaxed) == 0) {
      c->nf->prepare_wait(0);
      if(c->pred.load(std::memory_order_relaxed) == 0) c->nf->commit_wait(0);
      else                                             c->nf->cancel_wait(0);
    }
    c->ack.store(t, std::memory_order_release);
  }
}

// keeps the predicate's cache line away from the notifier so that its store
// lingers in the store buffer, widening the store->load reordering window
static void race_noise(RaceCtx* c) {
  unsigned v = 0;
  while(!c->stop.load(std::memory_order_relaxed)) {
    for(int i = 0; i < 128; ++i) c->noise.store(++v, std::memory_order_relaxed);
  }
}

static void race_round(int round) {

  tf::AtomicNotifier nf(2);          // slot 0 only, so notify_n(1) != notify_all
  RaceCtx c;
  c.nf = &nf;

  std::thread w(race_waiter, &c);

  const bool with_noise = ((round & 1) == 1) &&
                          (std::thread::hardware_concurrency() >= 4);
  std::thread n;
  if(with_noise) n = std::thread(race_noise, &c);

  unsigned t    = 0;
  unsigned rnd  = 0x9e3779b9u ^ (unsigned)round;
  auto     tbeg = Clock::now();

  while(since(tbeg) < RACE_SLICE) {

    ++t;
    c.pred.store(0, std::memory_order_relaxed);
    c.turn.store(t, std::memory_order_release);

    // xorshift: sample the whole prepare_wait/commit_wait window
    rnd ^= rnd << 13; rnd ^= rnd >> 17; rnd ^= rnd << 5;
    spin_delay(rnd % 400u);

    // publish the predicate with a plain relaxed store: the notifier itself is
    // documented to provide the necessary fence.
    c.pred.store(1, std::memory_order_relaxed);

    switch(t % 3) {
      case 0:  nf.notify_one();  break;
      case 1:  nf.notify_all();  break;
      default: nf.notify_n(1);   break;
    }

    auto s0 = Clock::now();
    HotBackoff bo;
    while(c.ack.load(std::memory_order_acquire) != t) {
      if(since(s0) > WAKE_TIMEOUT) {
        fail("lost wakeup: the waiter stayed blocked in commit_wait() even "
             "though the predicate was published before the notification");
      }
      bo();
    }
  }

  c.stop.store(1, std::memory_order_release);
  w.join();
  if(n.joinable()) n.join();

  if(nf.num_waiters() != 0)
    fail("waiter count was not restored to zero after the race round");
}

// ---------------------------------------------------------------------------

int main() {

  g_t0 = Clock::now();

  int round = 0;
  while(since(g_t0) < TOTAL_BUDGET && round < 1000000) {
    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    committed_round(true);    // all committed + notify_all  -> exactly NW wake
    committed_round(false);   // all committed + notify_one  -> exactly NW wake
    race_round(round);        // Dekker window hammering
  }

  std::fprintf(stderr, "no bug found after %d rounds (%.1fs)\n",
               round, since(g_t0));
  return 0;
}

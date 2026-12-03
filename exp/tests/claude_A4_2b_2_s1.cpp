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
// Stress test for lost wakeups / waiter-count corruption in tf::AtomicNotifier
// ---------------------------------------------------------------------------

using namespace std::chrono;

namespace {

struct Ctx {
  tf::AtomicNotifier*   nf {nullptr};
  unsigned              N  {0};
  std::atomic<unsigned> cur_round {0};   // published round id (generation)
  std::atomic<int>      flag      {0};   // the user predicate for this round
  std::atomic<unsigned> ready     {0};   // #waiters that entered commit_wait
  std::atomic<unsigned> done      {0};   // #waiters that finished the round
  std::atomic<bool>     stop      {false};
};

Ctx ctx;

// portable, cheap busy spin (no intrinsics needed)
inline void tiny_spin(unsigned n) {
  for(volatile unsigned i = 0; i < n; ++i) { }
}

inline uint64_t xorshift(uint64_t& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

// The documented waiting protocol:
//   if(predicate) act();
//   prepare_wait(); if(predicate) { cancel_wait(); act(); } commit_wait();
void waiter_fn(unsigned id, uint64_t seed) {

  uint64_t rng = seed | 1ull;

  for(unsigned r = 1; ; ++r) {

    // ---- wait for round r to be published ---------------------------------
    unsigned spins = 0;
    while(ctx.cur_round.load(std::memory_order_acquire) < r) {
      if(ctx.stop.load(std::memory_order_relaxed)) return;
      if(++spins < 200000u) std::this_thread::yield();
      else std::this_thread::sleep_for(microseconds(50));
    }
    if(ctx.stop.load(std::memory_order_relaxed)) return;

    // desynchronize arrivals so every notify sees a mixture of
    // "already parked" and "currently registering" waiters
    tiny_spin(static_cast<unsigned>(xorshift(rng) % 64u));

    // ---- wait until the predicate becomes true ----------------------------
    bool counted = false;
    while(ctx.flag.load(std::memory_order_acquire) == 0) {
      ctx.nf->prepare_wait(id);
      if(ctx.flag.load(std::memory_order_acquire) != 0) {
        ctx.nf->cancel_wait(id);
        break;
      }
      if(!counted) {
        counted = true;
        ctx.ready.fetch_add(1, std::memory_order_release);
      }
      ctx.nf->commit_wait(id);   // may block; must be released by notify_*
    }

    ctx.done.fetch_add(1, std::memory_order_release);
  }
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  unsigned N = hc * 2;                 // oversubscribe: widen the race window
  if(N < 4)  N = 4;
  if(N > 16) N = 16;

  ctx.N  = N;
  ctx.nf = new tf::AtomicNotifier(N);  // intentionally leaked: keeps the
                                       // internal dtor assert from masking our
                                       // own (more informative) diagnosis
  if(ctx.nf->size() < N) {
    fail("notifier reports fewer waiter slots than requested");
  }
  if(ctx.nf->num_waiters() != 0) {
    fail("fresh notifier does not report zero waiters");
  }

  std::vector<std::thread> ws;
  ws.reserve(N);
  for(unsigned i = 0; i < N; ++i) {
    ws.emplace_back(waiter_fn, i, 0x9e3779b97f4a7c15ull * (i + 1));
  }

  const auto     t0         = steady_clock::now();
  const auto     budget     = seconds(15);
  const unsigned MAX_ROUNDS = 3000;

  uint64_t rng = 0xdeadbeefcafef00dull;
  unsigned r   = 1;

  for(; r <= MAX_ROUNDS; ++r) {

    if(steady_clock::now() - t0 > budget) break;

    std::fprintf(stderr, "ROUND %u\n", r);

    ctx.flag.store(0, std::memory_order_relaxed);
    ctx.ready.store(0, std::memory_order_relaxed);
    ctx.done.store(0, std::memory_order_relaxed);
    ctx.cur_round.store(r, std::memory_order_release);   // open the round

    const unsigned mode = r % 3u;

    if(mode == 0) {
      // deep-park mode: make sure every waiter is really blocked in the futex
      auto w0 = steady_clock::now();
      while(ctx.ready.load(std::memory_order_acquire) < N &&
            steady_clock::now() - w0 < milliseconds(1000)) {
        std::this_thread::yield();
      }
      std::this_thread::sleep_for(microseconds(200));
    }
    else if(mode == 2) {
      // sweep the prepare_wait -> commit_wait window
      tiny_spin(static_cast<unsigned>(xorshift(rng) % 4000u));
    }
    // mode == 1: notify immediately, right into the registration window

    // ---- notifying side: predicate first, then notify ---------------------
    ctx.flag.store(1, std::memory_order_release);
    if(r & 1u) ctx.nf->notify_all();
    else       ctx.nf->notify_n(N);      // n >= size() -> notify_all path

    // ---- oracle 1: nobody may stay blocked -------------------------------
    bool ok = false;
    auto w1 = steady_clock::now();
    while(steady_clock::now() - w1 < milliseconds(1500)) {
      if(ctx.done.load(std::memory_order_acquire) == N) { ok = true; break; }
      std::this_thread::sleep_for(microseconds(100));
    }

    if(!ok) {
      // Try to rescue with additional notifications. If that unblocks them,
      // the earlier "predicate + notify_all" was definitively lost.
      bool rescued = false;
      for(int k = 0; k < 200 && !rescued; ++k) {
        ctx.nf->notify_all();
        std::this_thread::sleep_for(milliseconds(5));
        if(ctx.done.load(std::memory_order_acquire) == N) rescued = true;
      }
      if(rescued) {
        fail("lost wakeup: waiter(s) remained blocked in commit_wait although "
             "the predicate was set before notify_all(); a later extra "
             "notify_all() released them");
      }
      fail("lost wakeup/hang: waiter(s) never returned from commit_wait after "
           "the predicate was set and notify_all() was called");
    }

    // ---- oracle 2: waiter registrations must be balanced -----------------
    // Every prepare_wait is paired with exactly one cancel_wait or one
    // commit_wait, and all waiters have finished, so the notifier must report
    // zero registered waiters (this is the notifier's own dtor invariant).
    size_t nw = ctx.nf->num_waiters();
    for(int k = 0; k < 20 && nw != 0; ++k) {
      std::this_thread::sleep_for(milliseconds(1));
      nw = ctx.nf->num_waiters();
    }
    if(nw != 0) {
      std::fprintf(stderr, "num_waiters()=%zu after round %u (expected 0)\n",
                   nw, r);
      fail("waiter count corrupted: num_waiters() != 0 although every waiter "
           "completed its prepare_wait/commit_wait pairing (commit_wait failed "
           "to release the waiter registration; the count leaks into the epoch "
           "field and destroys the wakeup protocol)");
    }
  }

  // ---- shutdown ----------------------------------------------------------
  ctx.flag.store(1, std::memory_order_release);
  ctx.stop.store(true, std::memory_order_release);
  ctx.cur_round.store(r + 1000u, std::memory_order_release);
  ctx.nf->notify_all();
  for(auto& t : ws) t.join();

  if(ctx.nf->num_waiters() != 0) {
    fail("waiter count corrupted: num_waiters() != 0 after all waiter threads "
         "joined");
  }

  std::fprintf(stderr, "no bug found after %u rounds with %u waiters\n",
               r - 1, N);
  return 0;
}

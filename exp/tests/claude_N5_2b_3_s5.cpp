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

namespace {

constexpr int NW = 4;                 // number of waiter threads == notifier size
constexpr int TRIALS_PER_ROUND = 200;
constexpr int TIMEOUT_MS = 4000;

struct Shared {
  std::atomic<uint64_t> trial     {0};   // trial generation, bumped by main
  std::atomic<uint64_t> pred      {0};   // user predicate (generation based)
  std::atomic<int>      in_window {0};   // #waiters past prepare_wait
  std::atomic<int>      done      {0};   // #waiters that finished the trial
  std::atomic<int>      stop      {0};
  std::atomic<int>      delay[NW];       // per-waiter in-window delay
};

Shared*                  g_s  = nullptr;
tf::NonblockingNotifier* g_nf = nullptr;

using clk = std::chrono::steady_clock;

inline void burn(int d) {
  if(d < 0) {
    for(int i = 0; i < -d; ++i) std::this_thread::yield();
    return;
  }
  volatile int x = 0;
  for(int i = 0; i < d; ++i) { x = x + 1; }
  (void)x;
}

// ---------------------------------------------------------------------------
// waiter thread: follows exactly the documented two-phase protocol, but with a
// controlled delay inserted between prepare_wait and the predicate re-check so
// that the notifier can be interleaved right in the middle of the window.
// ---------------------------------------------------------------------------
void waiter_body(int wid) {

  uint64_t seen = g_s->trial.load(std::memory_order_acquire);

  for(;;) {
    // wait for the next trial
    for(;;) {
      if(g_s->stop.load(std::memory_order_acquire)) return;
      uint64_t t = g_s->trial.load(std::memory_order_acquire);
      if(t != seen) { seen = t; break; }
      std::this_thread::yield();
    }

    const uint64_t g = seen;

    // main guarantees that the predicate is false for generation g at this
    // point, so we always enter the two-phase protocol.
    g_nf->prepare_wait(wid);

    g_s->in_window.fetch_add(1, std::memory_order_release);

    // ---- this is the prepare_wait -> commit_wait window ----
    burn(g_s->delay[wid].load(std::memory_order_relaxed));

    if(g_s->pred.load(std::memory_order_seq_cst) >= g) {
      g_nf->cancel_wait(wid);
    }
    else {
      g_nf->commit_wait(wid);
    }
    // -------------------------------------------------------

    g_s->done.fetch_add(1, std::memory_order_release);
  }
}

bool wait_ge(std::atomic<int>& a, int v, int ms) {
  auto t0 = clk::now();
  while(a.load(std::memory_order_acquire) < v) {
    if(clk::now() - t0 > std::chrono::milliseconds(ms)) return false;
    std::this_thread::yield();
  }
  return true;
}

// ---------------------------------------------------------------------------
// Phase A: notify while every waiter sits between prepare_wait and commit_wait
// ---------------------------------------------------------------------------
void phase_A(int variant, const int* delays) {

  Shared& s = *g_s;

  s.in_window.store(0, std::memory_order_relaxed);
  s.done.store(0, std::memory_order_relaxed);
  for(int i = 0; i < NW; ++i) s.delay[i].store(delays[i], std::memory_order_relaxed);

  uint64_t g = s.trial.load(std::memory_order_relaxed) + 1;
  s.trial.store(g, std::memory_order_release);

  if(!wait_ge(s.in_window, NW, TIMEOUT_MS)) {
    fail("waiters never reached the prepare_wait/commit_wait window "
         "(prepare_wait appears to block or lose a waiter)");
  }

  // Every waiter has taken its pre-wait ticket; some are still inside the
  // window, some may already have committed and parked.  Publish the
  // predicate first, then notify -- this is the protocol's contract.
  s.pred.store(g, std::memory_order_seq_cst);

  switch(variant) {
    case 0:
      g_nf->notify_all();
      break;
    case 1:
      for(int i = 0; i < NW; ++i) g_nf->notify_one();  // NW wake-ups >= NW waiters
      break;
    case 2:
      g_nf->notify_n(NW);                              // NW >= size -> notify_all
      break;
    default:
      g_nf->notify_one();
      g_nf->notify_all();
      break;
  }

  if(!wait_ge(s.done, NW, TIMEOUT_MS)) {
    fail("lost wake-up: a waiter notified during the prepare_wait -> commit_wait "
         "window never returned from commit_wait/cancel_wait");
  }

  if(g_nf->num_waiters() != 0) {
    fail("a waiter is still registered as parked although every waiter "
         "reported completion of the wait protocol");
  }
}

// ---------------------------------------------------------------------------
// Phase B: nobody notifies -> every waiter must park and must stay parked,
//          then a single notify_all must release all of them.
// ---------------------------------------------------------------------------
void phase_B() {

  Shared& s = *g_s;

  s.in_window.store(0, std::memory_order_relaxed);
  s.done.store(0, std::memory_order_relaxed);
  for(int i = 0; i < NW; ++i) s.delay[i].store(0, std::memory_order_relaxed);

  uint64_t g = s.trial.load(std::memory_order_relaxed) + 1;
  s.trial.store(g, std::memory_order_release);

  if(!wait_ge(s.in_window, NW, TIMEOUT_MS)) {
    fail("waiters never reached the prepare_wait/commit_wait window (phase B)");
  }

  // no notification at all: all waiters must end up parked
  auto t0 = clk::now();
  while(g_nf->num_waiters() != static_cast<size_t>(NW)) {
    if(s.done.load(std::memory_order_acquire) != 0) {
      fail("commit_wait returned although no notification was ever issued "
           "(spurious / banked wake-up)");
    }
    if(clk::now() - t0 > std::chrono::milliseconds(TIMEOUT_MS)) {
      fail("waiters failed to park in commit_wait when no notification "
           "was issued");
    }
    std::this_thread::yield();
  }

  std::this_thread::sleep_for(std::chrono::milliseconds(2));

  if(s.done.load(std::memory_order_acquire) != 0) {
    fail("commit_wait returned although no notification was ever issued "
         "(spurious / banked wake-up)");
  }
  if(g_nf->num_waiters() != static_cast<size_t>(NW)) {
    fail("a committed waiter left the waiting set without any notification");
  }

  s.pred.store(g, std::memory_order_seq_cst);
  g_nf->notify_all();

  if(!wait_ge(s.done, NW, TIMEOUT_MS)) {
    fail("notify_all failed to release all committed waiters");
  }
  if(g_nf->num_waiters() != 0) {
    fail("a waiter is still parked after notify_all released everybody");
  }
}

} // namespace

// ---------------------------------------------------------------------------

int main() {

  g_s  = new Shared();
  g_nf = new tf::NonblockingNotifier(NW);   // intentionally leaked

  std::vector<std::thread> ts;
  ts.reserve(NW);
  for(int i = 0; i < NW; ++i) ts.emplace_back(waiter_body, i);

  const auto deadline = clk::now() + std::chrono::seconds(15);

  uint64_t rng = 0x9e3779b97f4a7c15ull;
  int round = 0;

  while(clk::now() < deadline) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    for(int t = 0; t < TRIALS_PER_ROUND; ++t) {

      int delays[NW];
      for(int i = 0; i < NW; ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        unsigned r = static_cast<unsigned>(rng >> 33);
        switch(r % 6) {
          case 0:  delays[i] = 0;                             break;
          case 1:  delays[i] = static_cast<int>(r % 16);       break;
          case 2:  delays[i] = static_cast<int>(r % 256);      break;
          case 3:  delays[i] = static_cast<int>(r % 4096);     break;
          case 4:  delays[i] = -1;                            break;
          default: delays[i] = static_cast<int>(r % 64);       break;
        }
      }

      phase_A(t & 3, delays);

      if(clk::now() >= deadline) break;
    }

    if((round & 7) == 0) {
      phase_B();
    }
  }

  g_s->stop.store(1, std::memory_order_release);
  for(auto& th : ts) th.join();

  std::fprintf(stderr, "no bug found after %d rounds\n", round);
  return 0;
}

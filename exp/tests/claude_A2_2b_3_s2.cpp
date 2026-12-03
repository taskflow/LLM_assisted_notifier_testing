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
// The test below stresses the two-phase wait protocol of tf::AtomicNotifier:
//
//    prepare_wait(w);            <-- waiter is now "registered"
//    if(predicate) { cancel_wait(w); ... }
//    commit_wait(w);             <-- waiter blocks until the epoch moves
//
// A notifying thread is deliberately scheduled *inside* the window between
// prepare_wait() and commit_wait().  The protocol guarantees that such a
// notification can never be lost: either the waiter observes the predicate and
// cancels, or the notifier bumps the epoch so that the subsequent commit_wait()
// returns immediately (or is woken up).  Anything else is a lost wakeup and
// manifests as a thread that never leaves commit_wait().
//
// Two interleaving modes are used:
//   mode 0 : the window is announced right after prepare_wait()  (notify may
//            land before or after the predicate re-check)
//   mode 1 : the window is announced *after* the predicate re-check, so the
//            notification is guaranteed to arrive after the waiter has decided
//            to block but (usually) before it actually calls commit_wait().
// ---------------------------------------------------------------------------

namespace {

tf::AtomicNotifier* g_ec = nullptr;     // leaked on purpose (never destroyed)

std::atomic<bool>     g_pred{false};    // user predicate
std::atomic<int>      g_stage{0};       // # of waiters that entered the window
std::atomic<int>      g_done{0};        // # of waiters that finished
std::atomic<unsigned> g_sink{0};        // spin sink

inline void spin(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    g_sink.fetch_add(1, std::memory_order_relaxed);
  }
}

// waiter thread ------------------------------------------------------------
void waiter_fn(size_t idx, int mode, unsigned d1, unsigned d2, bool longsleep) {

  // fast path check (predicate is always false at this point in a round)
  if(g_pred.load(std::memory_order_seq_cst)) {
    g_done.fetch_add(1, std::memory_order_release);
    return;
  }

  g_ec->prepare_wait(idx);

  if(mode == 0) {
    g_stage.fetch_add(1, std::memory_order_seq_cst);   // open the window here
  }

  spin(d1);

  if(g_pred.load(std::memory_order_seq_cst)) {
    g_ec->cancel_wait(idx);
    g_done.fetch_add(1, std::memory_order_release);
    return;
  }

  if(mode != 0) {
    g_stage.fetch_add(1, std::memory_order_seq_cst);   // open the window here
  }

  // ---- this is the critical gap: a notify may land right now --------------
  if(longsleep) {
    std::this_thread::sleep_for(std::chrono::microseconds(120));
  }
  else {
    spin(d2);
  }

  g_ec->commit_wait(idx);

  // Returning from commit_wait means the epoch moved, which can only be caused
  // by a notify_*, which in this test always happens *after* the predicate has
  // been published with a seq_cst store.  The fence pairs with the seq_cst
  // fence performed inside notify_*.
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if(!g_pred.load(std::memory_order_relaxed)) {
    fail("commit_wait returned although no notification had published the predicate");
  }

  g_done.fetch_add(1, std::memory_order_release);
}

// notifying thread ----------------------------------------------------------
void notifier_fn(int nwaiters, int kind, unsigned dn) {

  // wait until every waiter sits inside the prepare_wait/commit_wait window
  while(g_stage.load(std::memory_order_seq_cst) < nwaiters) {
    std::this_thread::yield();
  }

  spin(dn);

  g_pred.store(true, std::memory_order_seq_cst);

  switch(kind) {
    case 0:  g_ec->notify_one();               break;
    case 1:  g_ec->notify_all();               break;
    default: g_ec->notify_n(size_t(nwaiters)); break;
  }
}

} // namespace

int main() {

  g_ec = new tf::AtomicNotifier(2);   // never deleted

  const auto  t0         = std::chrono::steady_clock::now();
  const auto  budget     = std::chrono::seconds(18);
  const int   MAX_ROUNDS = 6000;

  uint64_t rng = 0x9E3779B97F4A7C15ull;
  auto next = [&rng]() {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
  };

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    const int  nwaiters  = (r % 3 == 0) ? 2 : 1;
    const int  mode      = (r % 2);
    // with two waiters we must use a broadcast, notify_one only promises one
    const int  kind      = (nwaiters == 2) ? ((r % 6 == 0) ? 1 : 2) : int(next() % 3);
    const bool longsleep = (r % 16 == 0);

    g_pred.store(false, std::memory_order_relaxed);
    g_stage.store(0, std::memory_order_relaxed);
    g_done.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    std::vector<std::thread> ws;
    ws.reserve(size_t(nwaiters));
    for(int i = 0; i < nwaiters; ++i) {
      unsigned d1 = unsigned(next() % 48);
      unsigned d2 = unsigned(next() % 24);
      ws.emplace_back(waiter_fn, size_t(i), mode, d1, d2, longsleep && i == 0);
    }
    std::thread nt(notifier_fn, nwaiters, kind, unsigned(next() % 32));

    // -- bounded wait for completion; a stuck commit_wait shows up here ------
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(800);
    while(g_done.load(std::memory_order_acquire) < nwaiters) {
      if(std::chrono::steady_clock::now() > deadline) {
        fail("lost wakeup: a waiter never returned from commit_wait after a "
             "notify issued inside the prepare_wait/commit_wait window");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    nt.join();
    for(auto& t : ws) t.join();

    if(g_ec->num_waiters() != 0) {
      fail("waiter count did not return to zero after all waiters completed");
    }

    if(std::chrono::steady_clock::now() - t0 > budget) {
      std::fprintf(stderr, "time budget reached after round %d\n", r);
      break;
    }
  }

  return 0;
}

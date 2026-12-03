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

static const double TIMEOUT_SEC = 4.0;   // per-rendezvous stall detection
static const double BUDGET_SEC  = 15.0;  // total normal-run budget

static inline uint32_t xs32(uint32_t& s) {
  s ^= s << 13; s ^= s >> 17; s ^= s << 5;
  return s;
}

// short, non-yielding delay used to slide the notifier into the
// prepare_wait/commit_wait window at different offsets
static inline void tiny_spin(unsigned n) {
  static thread_local volatile unsigned x = 0;
  for (unsigned i = 0; i < n; ++i) x = x + 1u;
}

// bounded wait; returns false if 'a' did not reach 'v' in time
static bool wait_for(std::atomic<int>& a, int v, double secs) {
  if (a.load(std::memory_order_acquire) == v) return true;
  auto t0 = std::chrono::steady_clock::now();
  for (unsigned spins = 0;; ++spins) {
    if (a.load(std::memory_order_acquire) == v) return true;
    if ((spins & 0xFFu) == 0xFFu) {
      std::this_thread::yield();
      if (std::chrono::steady_clock::now() - t0 >
          std::chrono::duration<double>(secs)) {
        return a.load(std::memory_order_acquire) == v;
      }
    }
  }
}

struct Shared {
  tf::NonblockingNotifier* nf {nullptr};
  std::atomic<int> pred {0};
  std::atomic<int> marker[2]    = {0, 0};   // waiter i entered the window
  std::atomic<int> wait_done[2] = {0, 0};   // waiter i left commit/cancel
  std::atomic<int> notify_done {0};
  std::atomic<int> reset_done {0};
  std::atomic<long long> progress {0};
  int K {0};
  int round {0};
};

// ---------------------------------------------------------------------------
// Shape A: single waiter, notify lands inside the prepare/commit window.
//
//   waiter:   prepare_wait(0) | marker | <delay> | recheck -> cancel|commit
//   notifier: wait marker     | <delay> | pred=1 | notify_*()
// ---------------------------------------------------------------------------

static void waiterA(Shared* s) {
  uint32_t rng = 0x1234567u ^ static_cast<uint32_t>(s->round * 2654435761u);
  for (int k = 1; k <= s->K; ++k) {

    if (s->pred.load(std::memory_order_acquire) != 0) {
      fail("predicate was already set at the beginning of an iteration "
           "(stale notification leaked across iterations)");
    }

    s->nf->prepare_wait(0);
    s->marker[0].store(k, std::memory_order_release);   // open the window

    tiny_spin(xs32(rng) % 192u);

    bool committed = false;
    if (s->pred.load(std::memory_order_acquire)) {
      s->nf->cancel_wait(0);
    }
    else {
      s->nf->commit_wait(0);   // must never block forever: notify is in flight
      committed = true;
    }

    // commit_wait can only return because the notifier consumed our ticket or
    // unparked us, and the notifier sets the predicate before notifying.
    if (committed && !wait_for(s->pred, 1, TIMEOUT_SEC)) {
      fail("commit_wait() returned although no notification had set the "
           "predicate (spurious/incorrect wake-up)");
    }

    if (!wait_for(s->notify_done, k, TIMEOUT_SEC)) {
      fail("notifier side stalled while the waiter was in the "
           "prepare_wait/commit_wait window");
    }

    s->pred.store(0, std::memory_order_release);
    s->reset_done.store(k, std::memory_order_release);
    s->progress.fetch_add(1, std::memory_order_relaxed);
  }
}

static void notifierA(Shared* s) {
  uint32_t rng = 0x9E3779B9u ^ static_cast<uint32_t>(s->round * 40503u + 7u);
  for (int k = 1; k <= s->K; ++k) {

    if (!wait_for(s->marker[0], k, TIMEOUT_SEC)) {
      fail("waiter did not reach the prepare_wait/commit_wait window in time "
           "(stuck inside prepare_wait or a previous wait)");
    }

    tiny_spin(xs32(rng) % 256u);   // slide into the window

    s->pred.store(1, std::memory_order_seq_cst);

    switch (k % 3) {
      case 0:  s->nf->notify_one();  break;
      case 1:  s->nf->notify_all();  break;
      default: s->nf->notify_n(1);   break;
    }

    s->notify_done.store(k, std::memory_order_release);

    if (!wait_for(s->reset_done, k, TIMEOUT_SEC)) {
      fail("waiter never returned from commit_wait() after the predicate was "
           "set and notify was issued (lost wake-up)");
    }
  }
}

// ---------------------------------------------------------------------------
// Shape B: two concurrent pre-waiters (ticket/epoch ordering) released by one
// notify_all() issued while both are inside the prepare/commit window.
// ---------------------------------------------------------------------------

static void waiterB(Shared* s, int id) {
  uint32_t rng = 0xB5297A4Du ^ static_cast<uint32_t>(s->round * 977 + id * 131);
  for (int k = 1; k <= s->K; ++k) {

    if (k > 1 && !wait_for(s->reset_done, k - 1, TIMEOUT_SEC)) {
      fail("round-trip rendezvous stalled between iterations "
           "(a thread is stuck in the notifier)");
    }

    s->nf->prepare_wait(static_cast<size_t>(id));
    s->marker[id].store(k, std::memory_order_release);

    tiny_spin(xs32(rng) % 192u);

    bool committed = false;
    if (s->pred.load(std::memory_order_acquire)) {
      s->nf->cancel_wait(static_cast<size_t>(id));
    }
    else {
      s->nf->commit_wait(static_cast<size_t>(id));
      committed = true;
    }

    if (committed && !wait_for(s->pred, 1, TIMEOUT_SEC)) {
      fail("commit_wait() returned although no notification had set the "
           "predicate (spurious/incorrect wake-up, 2-waiter case)");
    }

    s->wait_done[id].store(k, std::memory_order_release);
    s->progress.fetch_add(1, std::memory_order_relaxed);
  }
}

static void notifierB(Shared* s) {
  uint32_t rng = 0xCAFEB0BAu ^ static_cast<uint32_t>(s->round * 6151u + 3u);
  for (int k = 1; k <= s->K; ++k) {

    if (!wait_for(s->marker[0], k, TIMEOUT_SEC) ||
        !wait_for(s->marker[1], k, TIMEOUT_SEC)) {
      fail("a waiter did not reach the prepare_wait/commit_wait window in time "
           "(2-waiter case)");
    }

    tiny_spin(xs32(rng) % 256u);

    s->pred.store(1, std::memory_order_seq_cst);
    s->nf->notify_all();

    s->notify_done.store(k, std::memory_order_release);

    if (!wait_for(s->wait_done[0], k, TIMEOUT_SEC)) {
      fail("waiter 0 never returned from commit_wait() after notify_all() "
           "(lost wake-up)");
    }
    if (!wait_for(s->wait_done[1], k, TIMEOUT_SEC)) {
      fail("waiter 1 never returned from commit_wait() after notify_all() "
           "(lost wake-up)");
    }

    s->pred.store(0, std::memory_order_release);
    s->reset_done.store(k, std::memory_order_release);
  }
}

// ---------------------------------------------------------------------------

static void run_round(int round) {

  const int K = 300;

  tf::NonblockingNotifier nf(2);
  Shared* s = new Shared();
  s->nf    = &nf;
  s->K     = K;
  s->round = round;

  long long expected;

  if (round % 2) {
    expected = K;
    std::thread tw(waiterA, s);
    std::thread tn(notifierA, s);
    tw.join();
    tn.join();
  }
  else {
    expected = 2ll * K;
    std::thread w0(waiterB, s, 0);
    std::thread w1(waiterB, s, 1);
    std::thread tn(notifierB, s);
    w0.join();
    w1.join();
    tn.join();
  }

  if (s->progress.load(std::memory_order_relaxed) != expected) {
    fail("a waiter did not complete all iterations of the round");
  }
  if (nf.num_waiters() != 0) {
    fail("a committed waiter is still registered in the waiting set after all "
         "waits completed");
  }
  if (s->pred.load(std::memory_order_relaxed) != 0) {
    fail("predicate left set at the end of a round");
  }

  delete s;
  // ~NonblockingNotifier() asserts the internal state is clean here.
}

int main() {

  const auto t0 = std::chrono::steady_clock::now();

  for (int round = 1; round <= 100000; ++round) {

    if (std::chrono::steady_clock::now() - t0 >
        std::chrono::duration<double>(BUDGET_SEC)) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    run_round(round);
  }

  return 0;
}

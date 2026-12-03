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
// Stress test for lost wakeups in tf::NonblockingNotifier.
//
// Every round performs two phases:
//
//   Phase A (deterministic):
//     * all N worker threads are driven into the *committed* waiter state
//       (verified through notifier.num_waiters() == N, i.e. every waiter has
//       actually parked inside commit_wait()),
//     * only then is the predicate published and a known number K of
//       notifications is issued (notify_all(), K concurrent notify_one() from
//       helper threads, or K sequential notify_one()),
//     * the test then asserts that *exactly* K threads wake up -- no more,
//       no fewer -- and that the remaining N-K stay parked,
//     * finally notify_all() must release the rest.
//
//   Phase B (racy):
//     * the notification is issued while the workers are somewhere between
//       prepare_wait() and commit_wait(); the protocol guarantees that every
//       thread still returns (it either observes the predicate and cancels,
//       or it is woken). A lost wakeup here parks a thread forever.
//
// Every wait is bounded by a timeout; hitting a timeout is reported through
// fail() so a deadlock caused by a lost wakeup is turned into a clean
// detection instead of a hang.
// ---------------------------------------------------------------------------

namespace {

using Clock = std::chrono::steady_clock;

struct Shared {
  tf::NonblockingNotifier* nf = nullptr;
  size_t N = 0;

  // worker control
  std::atomic<uint64_t> go{0};     // phase the workers are allowed to enter
  std::atomic<uint64_t> pred{0};   // user predicate: pred >= phase => don't wait
  std::atomic<size_t>   woke{0};   // number of workers that returned this phase
  std::atomic<bool>     quit{false};

  // notifier-helper control
  std::atomic<uint64_t> ngo{0};
  std::atomic<size_t>   nk{0};     // helpers with index < nk issue notify_one()
  std::atomic<size_t>   ndone{0};
};

inline void idle_pause(int& spins) {
  if(spins < 256) {
    ++spins;
    std::this_thread::yield();
  }
  else {
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

template <typename F>
bool wait_for(F f, int ms) {
  const auto deadline = Clock::now() + std::chrono::milliseconds(ms);
  int spins = 0;
  while(!f()) {
    if(Clock::now() >= deadline) {
      return f();
    }
    idle_pause(spins);
  }
  return true;
}

void worker_fn(Shared* S, size_t id) {
  uint64_t phase = 1;
  for(;;) {
    int spins = 0;
    while(S->go.load(std::memory_order_acquire) < phase) {
      if(S->quit.load(std::memory_order_acquire)) {
        return;
      }
      idle_pause(spins);
    }

    // Two-phase wait protocol exactly as documented by the notifier.
    S->nf->prepare_wait(id);
    if(S->pred.load(std::memory_order_relaxed) >= phase) {
      S->nf->cancel_wait(id);
    }
    else {
      S->nf->commit_wait(id);
    }
    S->woke.fetch_add(1, std::memory_order_release);

    ++phase;
  }
}

void helper_fn(Shared* S, size_t h) {
  uint64_t phase = 1;
  for(;;) {
    int spins = 0;
    while(S->ngo.load(std::memory_order_acquire) < phase) {
      if(S->quit.load(std::memory_order_acquire)) {
        return;
      }
      idle_pause(spins);
    }
    if(h < S->nk.load(std::memory_order_relaxed)) {
      S->nf->notify_one();
    }
    S->ndone.fetch_add(1, std::memory_order_release);
    ++phase;
  }
}

char g_msg[512];

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;

  size_t N = static_cast<size_t>(hc) * 2;
  if(N < 4)  N = 4;
  if(N > 16) N = 16;

  const size_t H = (N < 4) ? N : 4;      // number of concurrent notifier threads

  tf::NonblockingNotifier nf(N);

  Shared S;
  S.nf = &nf;
  S.N  = N;

  std::vector<std::thread> workers;
  workers.reserve(N);
  for(size_t i = 0; i < N; ++i) {
    workers.emplace_back(worker_fn, &S, i);
  }
  std::vector<std::thread> helpers;
  helpers.reserve(H);
  for(size_t h = 0; h < H; ++h) {
    helpers.emplace_back(helper_fn, &S, h);
  }

  const auto t_begin  = Clock::now();
  const auto t_budget = t_begin + std::chrono::seconds(18);
  const int  MAX_ROUNDS = 2000;
  const int  TIMEOUT_MS = 3000;   // per-wait deadlock detection window

  uint64_t phase  = 0;
  uint64_t nphase = 0;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    if(Clock::now() >= t_budget) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    // ------------------------------------------------------------------
    // Phase A: force every thread into the committed waiter state first.
    // ------------------------------------------------------------------
    ++phase;
    S.woke.store(0, std::memory_order_relaxed);
    S.go.store(phase, std::memory_order_release);

    if(!wait_for([&]{ return nf.num_waiters() == N; }, TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "timeout in round %d: only %zu of %zu threads reached the committed "
        "waiter state (prepare_wait/commit_wait stalled or a waiter returned "
        "without any notification)", round, nf.num_waiters(), N);
      fail(g_msg);
    }

    if(S.woke.load(std::memory_order_acquire) != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: %zu thread(s) returned from the wait protocol before any "
        "notification was issued", round, S.woke.load());
      fail(g_msg);
    }

    // all N threads are now parked; publish predicate and notify exactly K
    size_t K = 0;
    const int mode = round % 3;

    if(mode == 0) {
      K = N;
      S.pred.store(phase, std::memory_order_relaxed);
      nf.notify_all();
    }
    else if(mode == 1) {
      K = 1 + static_cast<size_t>(round) % H;
      if(K > N - 1) K = N - 1;
      S.pred.store(phase, std::memory_order_relaxed);
      S.nk.store(K, std::memory_order_relaxed);
      S.ndone.store(0, std::memory_order_relaxed);
      S.ngo.store(++nphase, std::memory_order_release);
      if(!wait_for([&]{ return S.ndone.load(std::memory_order_acquire) == H; },
                   TIMEOUT_MS)) {
        std::snprintf(g_msg, sizeof(g_msg),
          "timeout in round %d: concurrent notify_one() calls did not return",
          round);
        fail(g_msg);
      }
    }
    else {
      K = 1 + static_cast<size_t>(round) % 3;
      if(K > N - 1) K = N - 1;
      S.pred.store(phase, std::memory_order_relaxed);
      for(size_t i = 0; i < K; ++i) {
        nf.notify_one();
      }
    }

    // exactly K threads must wake up
    if(!wait_for([&]{ return S.woke.load(std::memory_order_acquire) >= K; },
                 TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "lost wakeup in round %d (mode %d): %zu of %zu notified committed "
        "waiters woke up within the timeout", round, mode,
        S.woke.load(), K);
      fail(g_msg);
    }

    if(K < N) {
      // give any erroneous extra wakeup a chance to show up
      std::this_thread::sleep_for(std::chrono::milliseconds(1));

      const size_t w = S.woke.load(std::memory_order_acquire);
      if(w != K) {
        std::snprintf(g_msg, sizeof(g_msg),
          "round %d (mode %d): %zu threads woke up but only %zu notifications "
          "were issued", round, mode, w, K);
        fail(g_msg);
      }
      const size_t remaining = nf.num_waiters();
      if(remaining != N - K) {
        std::snprintf(g_msg, sizeof(g_msg),
          "round %d (mode %d): num_waiters() == %zu after %zu of %zu waiters "
          "were notified (expected %zu)", round, mode, remaining, K, N, N - K);
        fail(g_msg);
      }

      nf.notify_all();

      if(!wait_for([&]{ return S.woke.load(std::memory_order_acquire) == N; },
                   TIMEOUT_MS)) {
        std::snprintf(g_msg, sizeof(g_msg),
          "lost wakeup in round %d (mode %d): notify_all() left %zu of %zu "
          "committed waiters parked (deadlock detected by timeout)",
          round, mode, N - S.woke.load(), N);
        fail(g_msg);
      }
    }

    if(S.woke.load(std::memory_order_acquire) != N) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (mode %d): %zu threads completed the wait protocol, expected "
        "%zu", round, mode, S.woke.load(), N);
      fail(g_msg);
    }
    if(nf.num_waiters() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (mode %d): %zu committed waiter(s) remain after notify_all()",
        round, mode, nf.num_waiters());
      fail(g_msg);
    }

    // ------------------------------------------------------------------
    // Phase B: notify while the waiters race through prepare_wait/commit_wait.
    // Every thread must still return (cancelled or woken).
    // ------------------------------------------------------------------
    ++phase;
    S.woke.store(0, std::memory_order_relaxed);
    S.go.store(phase, std::memory_order_release);

    // pseudo-random tiny delay so the notification lands in different spots
    unsigned spin = (static_cast<unsigned>(round) * 2654435761u) % 3000u;
    for(volatile unsigned i = 0; i < spin; ++i) { }

    S.pred.store(phase, std::memory_order_relaxed);
    nf.notify_all();

    if(!wait_for([&]{ return S.woke.load(std::memory_order_acquire) == N; },
                 TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "lost wakeup in round %d (racy phase): %zu of %zu threads never "
        "returned although the predicate was set and notify_all() was called "
        "(deadlock detected by timeout)", round, N - S.woke.load(), N);
      fail(g_msg);
    }
    if(nf.num_waiters() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (racy phase): %zu committed waiter(s) remain after "
        "notify_all()", round, nf.num_waiters());
      fail(g_msg);
    }
  }

  // shutdown
  S.quit.store(true, std::memory_order_release);
  for(auto& t : workers) t.join();
  for(auto& t : helpers) t.join();

  if(nf.num_waiters() != 0) {
    fail("committed waiters remain after all threads finished");
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

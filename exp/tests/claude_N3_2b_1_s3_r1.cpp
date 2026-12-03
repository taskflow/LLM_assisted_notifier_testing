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

#include <cstdint>
#include <cstring>

namespace {

using Clock = std::chrono::steady_clock;

constexpr int MODE_NORMAL = 0;   // prepare_wait -> (cancel|commit)
constexpr int MODE_HOLD   = 1;   // prepare_wait -> hold in pre-wait -> commit

inline void idle_pause(int& spins) {
  if(spins < 128) {
    ++spins;
    std::this_thread::yield();
  }
  else {
    std::this_thread::sleep_for(std::chrono::microseconds(50));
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

struct Shared {
  tf::NonblockingNotifier* nf = nullptr;
  size_t N = 0;

  // worker control
  std::atomic<uint64_t> go{0};
  std::atomic<int>      mode{MODE_NORMAL};
  std::atomic<uint64_t> pred{0};
  std::atomic<size_t>   woke{0};
  std::atomic<size_t>   ready{0};     // threads parked inside the pre-wait stage
  std::atomic<int>      release{0};   // release the held pre-waiters
  std::atomic<bool>     quit{false};

  // notifier-helper control
  std::atomic<uint64_t> ngo{0};
  std::atomic<size_t>   ndone{0};
  size_t karg[8] = {0};               // published before the release-store of ngo
};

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

    const int mode = S->mode.load(std::memory_order_relaxed);

    if(mode == MODE_HOLD) {
      // enter the pre-waiting stage and stay there until released
      S->nf->prepare_wait(id);
      S->ready.fetch_add(1, std::memory_order_release);
      int s2 = 0;
      while(S->release.load(std::memory_order_acquire) == 0) {
        idle_pause(s2);
      }
      S->nf->commit_wait(id);
    }
    else {
      S->nf->prepare_wait(id);
      if(S->pred.load(std::memory_order_relaxed) >= phase) {
        S->nf->cancel_wait(id);
      }
      else {
        S->nf->commit_wait(id);
      }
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
    const size_t k = S->karg[h];
    if(k) {
      S->nf->notify_n(k);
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

  size_t H = 4;                 // concurrent notifier threads
  if(H > N - 1) H = N - 1;
  if(H < 2)     H = 2;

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

  const auto t_budget   = Clock::now() + std::chrono::seconds(15);
  const int  MAX_ROUNDS = 2000;
  const int  TIMEOUT_MS = 3000;

  uint64_t phase  = 0;
  uint64_t nphase = 0;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    if(Clock::now() >= t_budget) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    // ==================================================================
    // Sub-phase A: all waiters committed, a single notify_n(K), 2<=K<=N-1.
    // Exactly K waiters must wake up.
    // ==================================================================
    ++phase;
    S.woke.store(0, std::memory_order_relaxed);
    S.mode.store(MODE_NORMAL, std::memory_order_relaxed);
    S.go.store(phase, std::memory_order_release);

    if(!wait_for([&]{ return nf.num_waiters() == N; }, TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "timeout in round %d (sub-phase A): only %zu of %zu threads reached the "
        "committed waiter state", round, nf.num_waiters(), N);
      fail(g_msg);
    }
    if(S.woke.load(std::memory_order_acquire) != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (sub-phase A): %zu thread(s) returned from the wait protocol "
        "before any notification was issued", round, S.woke.load());
      fail(g_msg);
    }

    const size_t K = 2 + static_cast<size_t>(round) % (N - 2);   // 2 .. N-1

    S.pred.store(phase, std::memory_order_relaxed);
    nf.notify_n(K);

    if(!wait_for([&]{ return S.woke.load(std::memory_order_acquire) >= K; },
                 TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "lost wakeup in round %d (sub-phase A): notify_n(%zu) on %zu committed "
        "waiters woke only %zu thread(s) within the timeout",
        round, K, N, S.woke.load());
      fail(g_msg);
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(1));

    if(S.woke.load(std::memory_order_acquire) != K) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (sub-phase A): %zu threads woke up although only notify_n(%zu) "
        "was issued", round, S.woke.load(), K);
      fail(g_msg);
    }
    if(nf.num_waiters() != N - K) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (sub-phase A): num_waiters() == %zu after notify_n(%zu) on %zu "
        "committed waiters (expected %zu)",
        round, nf.num_waiters(), K, N, N - K);
      fail(g_msg);
    }

    nf.notify_all();
    if(!wait_for([&]{ return S.woke.load(std::memory_order_acquire) == N; },
                 TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "lost wakeup in round %d (sub-phase A): notify_all() left %zu of %zu "
        "committed waiters parked", round, N - S.woke.load(), N);
      fail(g_msg);
    }
    if(nf.num_waiters() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (sub-phase A): %zu committed waiter(s) remain after "
        "notify_all()", round, nf.num_waiters());
      fail(g_msg);
    }

    // ==================================================================
    // Sub-phase B: all waiters committed, H *concurrent* notify_n() calls
    // whose arguments sum up to exactly N -> all N waiters must wake up.
    // ==================================================================
    ++phase;
    S.woke.store(0, std::memory_order_relaxed);
    S.mode.store(MODE_NORMAL, std::memory_order_relaxed);
    S.go.store(phase, std::memory_order_release);

    if(!wait_for([&]{ return nf.num_waiters() == N; }, TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "timeout in round %d (sub-phase B): only %zu of %zu threads reached the "
        "committed waiter state", round, nf.num_waiters(), N);
      fail(g_msg);
    }

    S.pred.store(phase, std::memory_order_relaxed);
    {
      const size_t base = N / H;
      const size_t rem  = N % H;
      for(size_t h = 0; h < H; ++h) {
        S.karg[h] = base + ((h < rem) ? 1u : 0u);
      }
    }
    S.ndone.store(0, std::memory_order_relaxed);
    S.ngo.store(++nphase, std::memory_order_release);

    if(!wait_for([&]{ return S.ndone.load(std::memory_order_acquire) == H; },
                 TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "timeout in round %d (sub-phase B): concurrent notify_n() calls did not "
        "return", round);
      fail(g_msg);
    }

    if(!wait_for([&]{ return S.woke.load(std::memory_order_acquire) == N; },
                 TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "lost wakeup in round %d (sub-phase B): %zu concurrent notify_n() calls "
        "totalling %zu notifications woke only %zu of %zu committed waiters",
        round, H, N, S.woke.load(), N);
      fail(g_msg);
    }
    if(nf.num_waiters() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (sub-phase B): %zu committed waiter(s) remain", round,
        nf.num_waiters());
      fail(g_msg);
    }

    // ==================================================================
    // Sub-phase C: hold all N threads inside the *pre-waiting* stage, fire H
    // concurrent notify_n(1) and then release them.  Exactly H threads must
    // return without parking; the other N-H must become committed waiters.
    // ==================================================================
    ++phase;
    S.woke.store(0, std::memory_order_relaxed);
    S.ready.store(0, std::memory_order_relaxed);
    S.release.store(0, std::memory_order_relaxed);
    S.mode.store(MODE_HOLD, std::memory_order_relaxed);
    S.go.store(phase, std::memory_order_release);

    if(!wait_for([&]{ return S.ready.load(std::memory_order_acquire) == N; },
                 TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "timeout in round %d (sub-phase C): only %zu of %zu threads entered the "
        "pre-waiting stage", round, S.ready.load(), N);
      fail(g_msg);
    }
    if(nf.num_waiters() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (sub-phase C): num_waiters() == %zu although every thread is "
        "only in the pre-waiting stage", round, nf.num_waiters());
      fail(g_msg);
    }

    for(size_t h = 0; h < H; ++h) {
      S.karg[h] = 1;
    }
    S.ndone.store(0, std::memory_order_relaxed);
    S.ngo.store(++nphase, std::memory_order_release);

    if(!wait_for([&]{ return S.ndone.load(std::memory_order_acquire) == H; },
                 TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "timeout in round %d (sub-phase C): concurrent notify_n(1) calls did not "
        "return", round);
      fail(g_msg);
    }

    S.release.store(1, std::memory_order_release);

    if(!wait_for([&]{ return S.woke.load(std::memory_order_acquire) >= H; },
                 TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "lost notification in round %d (sub-phase C): %zu concurrent notify_n(1) "
        "calls were issued to %zu pre-waiters but only %zu thread(s) returned "
        "without parking", round, H, N, S.woke.load());
      fail(g_msg);
    }
    if(!wait_for([&]{ return nf.num_waiters() == N - H; }, TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (sub-phase C): num_waiters() == %zu after %zu notifications to "
        "%zu pre-waiters (expected %zu) -- a notification was lost or duplicated",
        round, nf.num_waiters(), H, N, N - H);
      fail(g_msg);
    }
    if(S.woke.load(std::memory_order_acquire) != H) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (sub-phase C): %zu threads returned early although only %zu "
        "notifications were issued", round, S.woke.load(), H);
      fail(g_msg);
    }

    nf.notify_all();
    if(!wait_for([&]{ return S.woke.load(std::memory_order_acquire) == N; },
                 TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "lost wakeup in round %d (sub-phase C): notify_all() left %zu of %zu "
        "waiters parked", round, N - S.woke.load(), N);
      fail(g_msg);
    }
    if(nf.num_waiters() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (sub-phase C): %zu committed waiter(s) remain after "
        "notify_all()", round, nf.num_waiters());
      fail(g_msg);
    }

    // ==================================================================
    // Sub-phase D: fully racy.  Notifications land anywhere between
    // prepare_wait() and commit_wait().  Only a permanent deadlock (one that
    // survives repeated notify_all()) is a bug.
    // ==================================================================
    ++phase;
    S.woke.store(0, std::memory_order_relaxed);
    S.mode.store(MODE_NORMAL, std::memory_order_relaxed);
    S.ndone.store(0, std::memory_order_relaxed);
    for(size_t h = 0; h < H; ++h) {
      S.karg[h] = 1 + (static_cast<size_t>(round) + h) % (N - 1);
    }
    S.go.store(phase, std::memory_order_release);

    unsigned spin = (static_cast<unsigned>(round) * 2654435761u) % 4096u;
    for(volatile unsigned i = 0; i < spin; ++i) { }

    S.pred.store(phase, std::memory_order_relaxed);
    S.ngo.store(++nphase, std::memory_order_release);
    nf.notify_n(1 + static_cast<size_t>(round) % (N - 1));

    if(!wait_for([&]{ return S.ndone.load(std::memory_order_acquire) == H; },
                 TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "timeout in round %d (racy phase): concurrent notify_n() calls did not "
        "return", round);
      fail(g_msg);
    }

    if(!wait_for([&]{ return S.woke.load(std::memory_order_acquire) == N; }, 50)) {
      const auto dl = Clock::now() + std::chrono::milliseconds(2000);
      while(S.woke.load(std::memory_order_acquire) < N && Clock::now() < dl) {
        nf.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      if(S.woke.load(std::memory_order_acquire) != N) {
        std::snprintf(g_msg, sizeof(g_msg),
          "deadlock in round %d (racy phase): %zu of %zu threads never returned "
          "although the predicate was set and notify_all() was issued repeatedly",
          round, N - S.woke.load(), N);
        fail(g_msg);
      }
    }
    if(nf.num_waiters() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (racy phase): %zu committed waiter(s) remain after the drain",
        round, nf.num_waiters());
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

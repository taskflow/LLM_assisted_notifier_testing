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
// Structure of one iteration:
//   1) main publishes an iteration id ("go") plus a mode
//   2) every worker enters the wait protocol for that mode
//   3) main forces *all* workers into the committed waiter state
//      (prepared == N and notifier.num_waiters() == N) before notifying
//   4) main notifies, then waits with a timeout for exactly N wakeups
//
// Modes:
//   0 : full barrier, sleep so all workers are really parked, then notify_all
//   1 : full barrier, notify_all immediately (races with commit_wait entry)
//   2 : Dekker race - workers use the predicate protocol
//       (prepare_wait / re-check predicate / cancel_wait or commit_wait)
//       while main sets the predicate and notifies at a random moment.
//       A missing fence on either side shows up as a permanent sleep here.
//   3 : full barrier, single notify_one (must wake at least one thread),
//       then notify_all until everybody is out.
//
// Any thread that never wakes up is detected by a bounded timeout, never by
// hanging: the process always terminates well inside the time budget.
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static volatile unsigned g_sink = 0;

static void spin_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    g_sink = g_sink + 1;                 // volatile: not optimized away
  }
}

[[noreturn]] static void failf(const char* fmt, long a, long b) {
  char buf[512];
  std::snprintf(buf, sizeof(buf), fmt, a, b);
  fail(buf);
}

struct Shared {
  tf::AtomicNotifier* notifier {nullptr};
  unsigned n {0};

  std::atomic<uint64_t> go       {0};   // iteration id published by main
  std::atomic<int>      stop     {0};
  std::atomic<int>      mode     {0};
  std::atomic<unsigned> prepared {0};   // #threads past prepare_wait
  std::atomic<unsigned> woken    {0};   // #threads out of the wait protocol
  std::atomic<int>      pred     {0};   // user predicate (mode 2)
};

// wait until f() is true, bounded by timeout; returns false on timeout
template <typename F>
static bool wait_until(F&& f, std::chrono::milliseconds timeout) {
  auto beg = clk::now();
  unsigned spins = 0;
  while(!f()) {
    if(clk::now() - beg > timeout) {
      return false;
    }
    if(++spins < 4096) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
  return true;
}

static void worker(Shared* S, unsigned id) {

  uint64_t seed = 88172645463325252ull + 2654435761ull * (id + 1);

  for(uint64_t it = 1; ; ++it) {

    // ---- wait for main to release iteration `it` (or to stop us) ----------
    unsigned spins = 0;
    for(;;) {
      if(S->go.load(std::memory_order_acquire) >= it) {
        break;
      }
      if(S->stop.load(std::memory_order_acquire)) {
        return;
      }
      if(++spins < 8192) {
        std::this_thread::yield();
      }
      else {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    }

    const int mode = S->mode.load(std::memory_order_relaxed);

    if(mode != 2) {
      // ---- unconditional wait: everybody becomes a committed waiter ------
      S->notifier->prepare_wait(id);
      S->prepared.fetch_add(1, std::memory_order_release);
      S->notifier->commit_wait(id);              // must be woken by main
      S->woken.fetch_add(1, std::memory_order_release);
    }
    else {
      // ---- Dekker / predicate protocol, staggered arrival -----------------
      seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
      spin_delay(static_cast<unsigned>(seed % 2048u));

      S->prepared.fetch_add(1, std::memory_order_release);

      if(S->pred.load(std::memory_order_acquire) == 0) {
        S->notifier->prepare_wait(id);
        if(S->pred.load(std::memory_order_acquire) != 0) {
          S->notifier->cancel_wait(id);
        }
        else {
          S->notifier->commit_wait(id);          // must not be lost
        }
      }
      S->woken.fetch_add(1, std::memory_order_release);
    }
  }
}

int main() {

  const auto WAIT_TIMEOUT = std::chrono::milliseconds(3000);
  const auto BUDGET       = std::chrono::milliseconds(12000);
  const int  MAX_ROUNDS   = 300;
  const int  ITERS        = 50;

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  unsigned N = hc < 4u ? 4u : (hc > 8u ? 8u : hc);

  tf::AtomicNotifier notifier(N);                // local: std::exit won't run ~

  Shared S;
  S.notifier = &notifier;
  S.n        = N;

  std::vector<std::thread> threads;
  threads.reserve(N);
  for(unsigned i = 0; i < N; ++i) {
    threads.emplace_back(worker, &S, i);
  }

  const auto t0 = clk::now();
  uint64_t it = 0;

  for(int round = 1; round <= MAX_ROUNDS && (clk::now() - t0) < BUDGET; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    for(int k = 0; k < ITERS; ++k) {

      if((clk::now() - t0) >= BUDGET) break;

      ++it;
      const int mode = static_cast<int>(it & 3u);

      // sanity: the notifier must be idle between iterations
      if(notifier.num_waiters() != 0) {
        failf("stale waiter count %ld before iteration %ld (expected 0)",
              (long)notifier.num_waiters(), (long)it);
      }

      S.prepared.store(0, std::memory_order_relaxed);
      S.woken.store(0, std::memory_order_relaxed);
      S.pred.store(0, std::memory_order_relaxed);
      S.mode.store(mode, std::memory_order_relaxed);
      S.go.store(it, std::memory_order_release);

      if(mode != 2) {
        // ---- (1) force every thread into the committed waiter state ------
        if(!wait_until([&]{ return S.prepared.load(std::memory_order_acquire) == N; },
                       WAIT_TIMEOUT)) {
          failf("timeout: only %ld of %ld threads reached the committed "
                "waiter state (prepare_wait)",
                (long)S.prepared.load(), (long)N);
        }
        if(notifier.num_waiters() != N) {
          failf("waiter count is %ld but %ld threads committed to waiting",
                (long)notifier.num_waiters(), (long)N);
        }
        // (3) nobody may leave commit_wait before any notification happened
        if(S.woken.load(std::memory_order_acquire) != 0) {
          failf("%ld of %ld threads returned from commit_wait without any "
                "notification (spurious wakeup)",
                (long)S.woken.load(), (long)N);
        }

        if(mode == 0) {
          // make sure the waiters are really parked in the futex
          std::this_thread::sleep_for(std::chrono::microseconds(300));
        }

        if(mode == 3) {
          notifier.notify_one();
          if(!wait_until([&]{ return S.woken.load(std::memory_order_acquire) >= 1; },
                         WAIT_TIMEOUT)) {
            failf("lost wakeup: notify_one() woke none of the %ld committed "
                  "waiters (%ld awake)", (long)N, (long)S.woken.load());
          }
          // release the rest; repeated notify_all is always legal
          auto beg = clk::now();
          while(S.woken.load(std::memory_order_acquire) < N) {
            if(clk::now() - beg > WAIT_TIMEOUT) break;
            notifier.notify_all();
            std::this_thread::sleep_for(std::chrono::microseconds(200));
          }
        }
        else {
          notifier.notify_all();
        }
      }
      else {
        // ---- Dekker race: predicate then notify --------------------------
        spin_delay(static_cast<unsigned>((it * 2654435761u) % 4096u));
        S.pred.store(1, std::memory_order_release);
        notifier.notify_all();
      }

      // ---- (2)+(3) bounded wait for exactly N wakeups --------------------
      if(!wait_until([&]{ return S.woken.load(std::memory_order_acquire) >= N; },
                     WAIT_TIMEOUT)) {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
          "lost wakeup / deadlock: iteration %llu (mode %d): only %u of %u "
          "threads woke up within the timeout (notifier still reports %zu waiters)",
          (unsigned long long)it, mode, S.woken.load(), N, notifier.num_waiters());
        fail(buf);
      }

      const unsigned w = S.woken.load(std::memory_order_acquire);
      if(w != N) {
        failf("wrong number of wakeups: %ld threads woke up, expected %ld",
              (long)w, (long)N);
      }

      // every waiter must have removed itself from the waiter count
      if(!wait_until([&]{ return notifier.num_waiters() == 0; },
                     std::chrono::milliseconds(1000))) {
        failf("waiter count not restored: %ld waiters remain after all %ld "
              "threads woke up", (long)notifier.num_waiters(), (long)N);
      }
    }
  }

  S.stop.store(1, std::memory_order_release);
  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    failf("waiter count %ld at shutdown (expected %ld)",
          (long)notifier.num_waiters(), 0L);
  }

  std::fprintf(stderr, "no bug found (%llu iterations, %u threads)\n",
               (unsigned long long)it, N);
  return 0;
}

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

namespace {

// ---------------------------------------------------------------------------
// Test idea
// ---------------------------------------------------------------------------
// Every trial performs the canonical two-phase wait:
//
//   prepare_wait(wid);
//   if (predicate) { cancel_wait(wid); }
//   else           { commit_wait(wid); }   // <-- window under test
//
// The notifier thread (the main thread here) waits until *all* waiters have
// completed prepare_wait(), then sets the predicate and notifies.  Because the
// waiters have already re-checked the predicate (and found it false) at that
// point, the notification is guaranteed to be delivered *inside* the
// prepare_wait -> commit_wait window.
//
// For a correct implementation the two-phase protocol guarantees that every
// waiter must make progress: either its pre-wait ticket is consumed by the
// notifier (commit_wait returns immediately), or it is pushed onto the waiter
// stack and later unparked.  The total number of notification "units" issued
// per trial is always >= the number of participating waiters, so no waiter may
// stay blocked.  A waiter that never returns therefore is a lost wake-up.
// ---------------------------------------------------------------------------

constexpr int NW = 4;   // number of waiter threads (= notifier capacity)

struct Shared {
  Shared() : notifier(static_cast<size_t>(NW)) {}

  tf::NonblockingNotifier notifier;

  std::atomic<uint64_t> trial     {0};   // published by the driver
  std::atomic<int>      prepared  {0};   // waiters finished prepare_wait
  std::atomic<int>      done      {0};   // waiters finished commit/cancel
  std::atomic<int>      predicate {0};   // user-level wait predicate
  std::atomic<int>      stop      {0};
  std::atomic<uint64_t> ncommit   {0};
  std::atomic<uint64_t> ncancel   {0};
};

inline uint32_t mix32(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return static_cast<uint32_t>(x ^ (x >> 31));
}

// portable, non-elidable short delay
void tiny_delay(uint32_t n) {
  volatile uint32_t s = 0;
  for(uint32_t i = 0; i < n; ++i) {
    s = s + i + 1;
  }
}

// wait until counter reaches target; false on timeout
bool wait_for_count(std::atomic<int>& a, int target,
                    std::chrono::milliseconds tmo) {
  const auto start = std::chrono::steady_clock::now();
  for(uint64_t i = 0; ; ++i) {
    if(a.load(std::memory_order_acquire) >= target) {
      return true;
    }
    if(i > 256) {
      std::this_thread::yield();
      if((i & 255u) == 0) {
        if(std::chrono::steady_clock::now() - start > tmo) {
          return false;
        }
      }
    }
  }
}

void waiter_body(Shared* Sp, int wid) {

  Shared& S = *Sp;
  uint64_t my = 1;

  for(;;) {

    // ---- wait for the next trial -----------------------------------------
    uint32_t spins = 0;
    while(S.trial.load(std::memory_order_acquire) < my) {
      if(S.stop.load(std::memory_order_acquire)) {
        return;
      }
      if(++spins > 1024) {
        spins = 0;
        std::this_thread::yield();
      }
    }
    if(S.stop.load(std::memory_order_acquire)) {
      return;
    }

    const uint32_t r = mix32(my * 1000003ull + static_cast<uint64_t>(wid) * 7919ull);

    // 1/8 of the trials re-check the predicate *late* (i.e. after the
    // notification may already have happened) to also exercise the
    // cancel_wait leg of the very same window.
    const bool late_check = (((r >> 20) & 7u) == 0u);

    // ---- phase 1 ---------------------------------------------------------
    S.notifier.prepare_wait(static_cast<size_t>(wid));

    bool commit = true;

    if(!late_check) {
      // predicate is still guaranteed to be false here (the driver only sets
      // it after every waiter has signalled 'prepared')
      if(S.predicate.load(std::memory_order_seq_cst)) {
        S.notifier.cancel_wait(static_cast<size_t>(wid));
        commit = false;
      }
    }

    S.prepared.fetch_add(1, std::memory_order_release);

    // ---- the window: jitter so the notify lands anywhere inside it -------
    switch(r & 7u) {
      case 0:  break;
      case 1:  tiny_delay(1 + ((r >> 3) & 7u));    break;
      case 2:  tiny_delay(1 + ((r >> 3) & 63u));   break;
      case 3:  tiny_delay(1 + ((r >> 3) & 255u));  break;
      case 4:  std::this_thread::yield();          break;
      case 5:  tiny_delay(1 + ((r >> 3) & 31u));
               std::this_thread::yield();          break;
      case 6:  tiny_delay(1 + ((r >> 3) & 127u));  break;
      default: break;
    }

    if(commit && late_check) {
      if(S.predicate.load(std::memory_order_seq_cst)) {
        S.notifier.cancel_wait(static_cast<size_t>(wid));
        commit = false;
      }
    }

    // ---- phase 2 ---------------------------------------------------------
    if(commit) {
      S.notifier.commit_wait(static_cast<size_t>(wid));

      // We may only be released because of a notification, and every
      // notification of this test is preceded by predicate = 1.
      bool ok = false;
      for(int i = 0; i < 300000 && !ok; ++i) {
        if(S.predicate.load(std::memory_order_seq_cst)) {
          ok = true;
        }
        else if((i & 1023) == 1023) {
          std::this_thread::yield();
        }
      }
      if(!ok) {
        fail("commit_wait returned although no notification had been issued "
             "(spurious wake-up out of the prepare_wait/commit_wait window)");
      }
      S.ncommit.fetch_add(1, std::memory_order_relaxed);
    }
    else {
      S.ncancel.fetch_add(1, std::memory_order_relaxed);
    }

    S.done.fetch_add(1, std::memory_order_release);
    ++my;
  }
}

} // namespace

int main() {

  Shared S;

  std::vector<std::thread> ws;
  ws.reserve(NW);
  for(int i = 0; i < NW; ++i) {
    ws.emplace_back(waiter_body, &S, i);
  }

  const auto t0        = std::chrono::steady_clock::now();
  const auto budget    = std::chrono::milliseconds(16000);
  const auto tmo       = std::chrono::milliseconds(3000);
  const int  TRIALS    = 100;
  const int  MAX_ROUND = 200000;

  uint64_t trial  = 0;
  bool     timeup = false;

  for(int round = 1; round <= MAX_ROUND && !timeup; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    for(int t = 0; t < TRIALS; ++t) {

      // ---- reset & publish the trial ------------------------------------
      S.prepared.store(0, std::memory_order_relaxed);
      S.done.store(0, std::memory_order_relaxed);
      S.predicate.store(0, std::memory_order_relaxed);
      ++trial;
      S.trial.store(trial, std::memory_order_release);

      // ---- all waiters are now inside the two-phase protocol ------------
      if(!wait_for_count(S.prepared, NW, tmo)) {
        fail("prepare_wait() did not complete for all waiters "
             "(pre-wait stage blocked)");
      }

      const uint32_t r = mix32(trial * 0x9E3779B1ull + 12345u);

      // jitter on the notifier side, so the notification lands at different
      // points of the prepare_wait -> commit_wait transition
      switch(r & 3u) {
        case 0:  break;
        case 1:  tiny_delay(1 + ((r >> 2) & 15u));  break;
        case 2:  tiny_delay(1 + ((r >> 2) & 127u)); break;
        default: std::this_thread::yield();         break;
      }

      // ---- the interleaved notifier call --------------------------------
      S.predicate.store(1, std::memory_order_seq_cst);

      switch((r >> 16) % 3u) {
        case 0:
          S.notifier.notify_all();
        break;

        case 1:
          for(int k = 0; k < NW; ++k) {
            S.notifier.notify_one();
          }
        break;

        default: {
          const size_t k = 1 + ((r >> 18) % static_cast<uint32_t>(NW - 1));
          S.notifier.notify_n(k);
          for(size_t j = k; j < static_cast<size_t>(NW); ++j) {
            S.notifier.notify_one();
          }
        } break;
      }

      // ---- every waiter must make progress ------------------------------
      if(!wait_for_count(S.done, NW, tmo)) {
        fail("a waiter stayed blocked in commit_wait() although the "
             "notification was issued inside the prepare_wait/commit_wait "
             "window (lost wake-up)");
      }
    }

    timeup = (std::chrono::steady_clock::now() - t0) > budget;
  }

  // ---- shut down -------------------------------------------------------
  S.stop.store(1, std::memory_order_release);
  S.trial.store(trial + 1, std::memory_order_release);
  for(auto& th : ws) {
    th.join();
  }

  std::fprintf(stderr, "no bug found (trials=%llu commits=%llu cancels=%llu)\n",
               static_cast<unsigned long long>(trial),
               static_cast<unsigned long long>(S.ncommit.load()),
               static_cast<unsigned long long>(S.ncancel.load()));

  return 0;
}

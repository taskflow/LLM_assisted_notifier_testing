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
// This test attacks the window between prepare_wait() and commit_wait().
//
// The two-phase protocol guarantees:
//
//   (P1) If a notifier stores the predicate and then calls notify_*(), and the
//        notify happens after a waiter's prepare_wait(), then the waiter must
//        leave the protocol: either its own re-check of the predicate succeeds
//        (cancel_wait), or commit_wait() must return (epoch already advanced,
//        or it gets unparked).  It must never stay blocked forever.
//
//   (P2) If nobody notifies, commit_wait() must actually block (a waiter must
//        not leak out of the waiting set without a notification).
//
//   (P3) When every waiter has left the protocol, num_waiters() must be 0.
//
// Section 1 drives a single waiter and lands the notification exactly inside
// the prepare_wait/commit_wait window (and, for other rounds, slightly before
// or after it).  Section 2 does the same with several waiters concurrently in
// the pre-waiting stage so that the ticket/epoch ordering inside commit_wait()
// is exercised as well.
// ---------------------------------------------------------------------------

static void busy_spin(uint32_t n) {
  volatile uint32_t sink = 0;
  for (uint32_t i = 0; i < n; ++i) {
    sink = sink + i;
  }
  (void)sink;
}

template <typename F>
static bool wait_for(F&& f, int ms) {
  auto t0 = std::chrono::steady_clock::now();
  int iter = 0;
  while (!f()) {
    if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(ms)) {
      return f();
    }
    if (++iter < 4000) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
  return true;
}

int main() {

  int round = 0;
  const auto T0 = std::chrono::steady_clock::now();
  auto elapsed_ms = [&]() -> long long {
    return (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::steady_clock::now() - T0).count();
  };
  const long long BUDGET_S1 =  9000;   // ms
  const long long BUDGET_S2 = 17000;   // ms

  // -------------------------------------------------------------------------
  // Section 1: one waiter, one notifier, notification injected in the window
  // -------------------------------------------------------------------------
  {
    tf::NonblockingNotifier nf(2);          // size 2 so notify_n(1) != notify_all

    std::atomic<int>  go{0}, prepared{0}, done{0}, pred{0};
    std::atomic<bool> stop{false};

    std::thread waiter([&]{
      uint32_t rng = 0x9e3779b9u;
      for (int r = 1; ; ++r) {
        while (go.load(std::memory_order_acquire) != r) {
          if (stop.load(std::memory_order_relaxed)) return;
          std::this_thread::yield();
        }
        // canonical waiting pattern
        if (pred.load(std::memory_order_acquire) == 0) {
          nf.prepare_wait(0);
          prepared.store(r, std::memory_order_release);   // window opens here
          rng = rng * 1664525u + 1013904223u;
          busy_spin((rng >> 13) % 96);
          if (pred.load(std::memory_order_acquire)) {
            nf.cancel_wait(0);
          }
          else {
            nf.commit_wait(0);                            // must return
          }
        }
        done.store(r, std::memory_order_release);
      }
    });

    uint32_t rng = 12345u;
    const int R1 = 1500;

    for (int r = 1; r <= R1; ++r) {

      ++round;
      std::fprintf(stderr, "ROUND %d\n", round);
      if (elapsed_ms() > BUDGET_S1) break;

      pred.store(0, std::memory_order_relaxed);
      go.store(r, std::memory_order_release);

      if (!wait_for([&]{ return prepared.load(std::memory_order_acquire) == r; }, 5000)) {
        fail("waiter never came back from prepare_wait");
      }

      rng = rng * 1664525u + 1013904223u;
      const uint32_t k = (rng >> 11) % 100;

      if (r % 25 == 0) {
        // (P2) nobody notifies -> the waiter has to stay inside commit_wait
        if (wait_for([&]{ return done.load(std::memory_order_acquire) == r; }, 20)) {
          fail("waiter left the wait protocol although no notification was issued");
        }
        pred.store(1, std::memory_order_release);
        nf.notify_all();                                  // release it again
      }
      else {
        // land the notification at various points around the window
        if      (k < 55) busy_spin((rng >> 17) % 256);
        else if (k < 75) { /* immediately: right inside the window */ }
        else if (k < 90) std::this_thread::yield();
        else             std::this_thread::sleep_for(std::chrono::microseconds(300));

        pred.store(1, std::memory_order_release);
        switch (k % 3) {
          case 0:  nf.notify_one(); break;
          case 1:  nf.notify_n(1);  break;
          default: nf.notify_all(); break;
        }
      }

      // (P1)
      if (!wait_for([&]{ return done.load(std::memory_order_acquire) == r; }, 3000)) {
        for (int i = 0; i < 200 && done.load(std::memory_order_acquire) != r; ++i) {
          nf.notify_all();
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        fail("lost wake-up: waiter stayed blocked although the notification "
             "was issued after its prepare_wait");
      }

      // (P3)
      if (nf.num_waiters() != 0) {
        fail("num_waiters() is non-zero although no thread is in the waiting set");
      }
    }

    stop.store(true, std::memory_order_relaxed);
    waiter.join();
  }

  // -------------------------------------------------------------------------
  // Section 2: several waiters simultaneously inside the window
  // -------------------------------------------------------------------------
  {
    const int W = 4;
    tf::NonblockingNotifier nf(W);

    std::atomic<int>  go{0}, arrived{0}, done{0}, pred{0};
    std::atomic<bool> stop{false};

    std::vector<std::thread> ts;
    for (int w = 0; w < W; ++w) {
      ts.emplace_back([&, w]{
        uint32_t rng = 0x85ebca6bu + 7919u * (uint32_t)w;
        for (int r = 1; ; ++r) {
          while (go.load(std::memory_order_acquire) != r) {
            if (stop.load(std::memory_order_relaxed)) return;
            std::this_thread::yield();
          }
          if (pred.load(std::memory_order_acquire) == 0) {
            nf.prepare_wait((size_t)w);
            arrived.fetch_add(1, std::memory_order_release);
            rng = rng * 1664525u + 1013904223u;
            busy_spin((rng >> 12) % 192);
            if (pred.load(std::memory_order_acquire)) {
              nf.cancel_wait((size_t)w);
            }
            else {
              nf.commit_wait((size_t)w);
            }
          }
          done.fetch_add(1, std::memory_order_release);
        }
      });
    }

    const int R2 = 600;

    for (int r = 1; r <= R2; ++r) {

      ++round;
      std::fprintf(stderr, "ROUND %d\n", round);
      if (elapsed_ms() > BUDGET_S2) break;

      pred.store(0, std::memory_order_relaxed);
      arrived.store(0, std::memory_order_relaxed);
      done.store(0, std::memory_order_relaxed);
      go.store(r, std::memory_order_release);

      // wait until every waiter is past prepare_wait (i.e. inside the window
      // or already committed)
      if (!wait_for([&]{ return arrived.load(std::memory_order_acquire) == W; }, 5000)) {
        fail("some waiter never came back from prepare_wait");
      }

      pred.store(1, std::memory_order_release);
      switch (r % 3) {
        case 0:  nf.notify_all();      break;
        case 1:  nf.notify_n((size_t)W); break;
        default: for (int i = 0; i < W; ++i) nf.notify_one(); break;
      }

      // every waiter must leave the protocol
      if (!wait_for([&]{ return done.load(std::memory_order_acquire) == W; }, 3000)) {
        for (int i = 0; i < 200 && done.load(std::memory_order_acquire) != W; ++i) {
          nf.notify_all();
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        fail("lost wake-up with several waiters in the prepare_wait/commit_wait "
             "window: not all waiters were released");
      }

      if (nf.num_waiters() != 0) {
        fail("num_waiters() is non-zero although all waiters left the waiting set");
      }
    }

    stop.store(true, std::memory_order_relaxed);
    for (auto& t : ts) t.join();
  }

  return 0;
}

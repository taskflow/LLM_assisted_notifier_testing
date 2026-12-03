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
// Test: hammer the window between prepare_wait() and commit_wait().
//
// Waiter (exactly the documented protocol):
//     if(predicate) -> done
//     prepare_wait(slot)
//     if(predicate) { cancel_wait(slot); -> done }
//     commit_wait(slot)                       // <-- must not block forever
//
// Notifier:
//     predicate = true
//     notify_all()
//
// The notifier's offset relative to the waiter is swept round by round so the
// notification is delivered (a) before the waiter registers, (b) between the
// fetch_add of prepare_wait and the predicate re-check, (c) between the
// predicate re-check and commit_wait, and (d) after the waiter is asleep.
//
// For a correct notifier every one of those interleavings must let *all*
// waiters return: either the waiter observes the predicate, or the notifier
// observes the waiter and bumps the epoch.  A waiter that stays blocked is a
// lost wakeup.
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static constexpr int NW = 2;   // number of waiter threads / slots

static inline void spin(unsigned n) {
  static thread_local volatile unsigned sink = 0;
  for(unsigned i = 0; i < n; ++i) sink = sink + 1;   // volatile: not optimized out
}

struct Shared {
  std::atomic<unsigned> round   {0};
  std::atomic<int>      pred    {0};
  std::atomic<int>      done    {0};
  std::atomic<int>      notified{0};
  std::atomic<int>      quit    {0};
  std::atomic<unsigned> jw{0}, jn{0}, jc{0};
};

static Shared S;
static tf::AtomicNotifier* NOTIF = nullptr;   // intentionally leaked (no dtor assert at exit)

static inline bool wait_round(unsigned r) {
  unsigned n = 0;
  while(S.round.load(std::memory_order_acquire) != r) {
    if(S.quit.load(std::memory_order_relaxed)) return false;
    if(++n > 4000) std::this_thread::yield();
  }
  return true;
}

static void waiter_main(size_t slot) {
  for(unsigned r = 1; ; ++r) {
    if(!wait_round(r)) return;

    spin(S.jw.load(std::memory_order_relaxed) + static_cast<unsigned>(slot));

    if(S.pred.load(std::memory_order_relaxed) == 0) {
      NOTIF->prepare_wait(slot);
      if(S.pred.load(std::memory_order_relaxed) != 0) {
        NOTIF->cancel_wait(slot);
      }
      else {
        // widen the prepare_wait -> commit_wait window on odd rounds
        spin(S.jc.load(std::memory_order_relaxed));
        NOTIF->commit_wait(slot);
      }
    }

    S.done.fetch_add(1, std::memory_order_acq_rel);
  }
}

static void notifier_main() {
  for(unsigned r = 1; ; ++r) {
    if(!wait_round(r)) return;
    spin(S.jn.load(std::memory_order_relaxed));
    S.pred.store(1, std::memory_order_relaxed);
    NOTIF->notify_all();
    S.notified.store(1, std::memory_order_release);
  }
}

int main() {

  NOTIF = new tf::AtomicNotifier(NW);

  std::vector<std::thread> ths;
  for(int i = 0; i < NW; ++i) ths.emplace_back(waiter_main, static_cast<size_t>(i));
  ths.emplace_back(notifier_main);

  const auto t_start = clk::now();
  const auto budget  = std::chrono::seconds(12);
  const unsigned MAXR = 10000;

  for(unsigned r = 1; r <= MAXR; ++r) {

    std::fprintf(stderr, "ROUND %u\n", r);

    if(clk::now() - t_start > budget) break;

    // all threads of the previous round have finished here
    if(NOTIF->num_waiters() != 0) {
      fail("waiter count is not zero although every waiter completed its wait "
           "(cancel_wait/commit_wait did not restore the counter)");
    }

    S.pred.store(0, std::memory_order_relaxed);
    S.done.store(0, std::memory_order_relaxed);
    S.notified.store(0, std::memory_order_relaxed);

    // sweep the notifier offset across the prepare_wait/commit_wait window
    S.jn.store(r % 96, std::memory_order_relaxed);
    S.jw.store((r / 96) % 24, std::memory_order_relaxed);
    S.jc.store((r % 2) ? ((r / 3) % 48) : 0u, std::memory_order_relaxed);

    S.round.store(r, std::memory_order_release);   // release both sides

    // ---- wait until the notification has actually been issued -------------
    bool bail = false;
    {
      auto t0 = clk::now();
      unsigned n = 0;
      while(S.notified.load(std::memory_order_acquire) == 0) {
        if(++n > 4000) {
          std::this_thread::yield();
          if(clk::now() - t0 > std::chrono::seconds(5)) { bail = true; break; }
        }
      }
    }
    if(bail) {
      std::fprintf(stderr,
        "notifier thread did not return from notify_all() within 5s; "
        "stopping without a verdict\n");
      break;
    }

    // ---- from now on every waiter must be able to finish ------------------
    {
      auto t0 = clk::now();
      while(S.done.load(std::memory_order_acquire) != NW) {
        if(clk::now() - t0 > std::chrono::milliseconds(300)) break;
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
    }

    if(S.done.load(std::memory_order_acquire) != NW) {

      // Long quiescent grace period: no further notification is issued.
      // A merely descheduled thread finishes here; a thread that is blocked
      // inside commit_wait cannot.
      auto t1 = clk::now();
      while(S.done.load(std::memory_order_acquire) != NW &&
            clk::now() - t1 < std::chrono::milliseconds(1500)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }

      if(S.done.load(std::memory_order_acquire) != NW) {
        // Confirm the diagnosis: an additional notification must release it.
        bool rescued = false;
        for(int i = 0; i < 200 && !rescued; ++i) {
          NOTIF->notify_all();
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
          rescued = (S.done.load(std::memory_order_acquire) == NW);
        }
        if(rescued) {
          fail("lost wakeup: a waiter remained blocked in commit_wait even though "
               "the predicate had been set and notify_all() had already returned "
               "(an extra notify_all() released it)");
        }
        fail("waiter permanently stuck in the prepare_wait/commit_wait window: "
             "no progress even after repeated notify_all()");
      }
    }

    if(NOTIF->num_waiters() != 0) {
      fail("waiter count not restored to zero after all waiters left the wait");
    }
  }

  S.quit.store(1, std::memory_order_release);
  S.round.store(0xFFFFFFFFu, std::memory_order_release);
  for(auto& t : ths) t.join();

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

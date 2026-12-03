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
// The test below targets the two-phase wait protocol of tf::AtomicNotifier:
//
//    prepare_wait(w)  ->  [ WINDOW: predicate re-check ]  ->  commit_wait(w)
//
// A notifier call that lands inside the WINDOW must never be lost: since
// prepare_wait has already published the waiter (waiter count != 0) and
// snapshotted the epoch, a notify inside the window has to bump the epoch so
// that the following commit_wait returns immediately instead of blocking.
// In addition, the waiter bookkeeping must be restored: once commit_wait
// returns (or cancel_wait is called), the waiter must no longer be counted.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

template <typename Pred>
bool spin_until(Pred p, std::chrono::milliseconds tmo) {
  const auto s = clk::now();
  while(!p()) {
    if(clk::now() - s > tmo) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  return true;
}

inline void burn(int n) {
  volatile int x = 0;
  for(int i=0; i<n; ++i) { x = x + 1; }
  (void)x;
}

} // namespace

int main() {

  const auto t0 = clk::now();
  const auto TIME_BUDGET = std::chrono::seconds(18);
  const int  ROUNDS      = 400;

  for(int r = 1; r <= ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    if(clk::now() - t0 > TIME_BUDGET) {
      break;
    }

    // -----------------------------------------------------------------------
    // Phase 0: basic bookkeeping of the prepare/cancel pair (no concurrency).
    // -----------------------------------------------------------------------
    {
      auto* ec = new tf::AtomicNotifier(2);
      if(ec->num_waiters() != 0) {
        fail("fresh notifier reports a non-zero waiter count");
      }
      ec->prepare_wait(0);
      if(ec->num_waiters() != 1) {
        fail("prepare_wait did not register exactly one waiter");
      }
      ec->cancel_wait(0);
      if(ec->num_waiters() != 0) {
        fail("cancel_wait did not un-register the waiter");
      }
      delete ec;
    }

    // -----------------------------------------------------------------------
    // Phase A: deterministic interleaving *inside* the prepare/commit window.
    //
    // The waiter thread parks after prepare_wait and only proceeds to
    // commit_wait once the main thread has performed the notify.  Hence the
    // notify provably happens in the window, and commit_wait must return.
    // -----------------------------------------------------------------------
    {
      auto* ec = new tf::AtomicNotifier(4);

      std::atomic<int> prepared{0};
      std::atomic<int> notified{0};
      std::atomic<int> done{0};

      std::thread w([&]{
        ec->prepare_wait(0);
        prepared.store(1, std::memory_order_release);
        // stay in the window until the notify has been issued
        while(notified.load(std::memory_order_acquire) == 0) {
          std::this_thread::yield();
        }
        // the epoch has been bumped in the window -> must not block
        ec->commit_wait(0);
        done.store(1, std::memory_order_release);
      });

      if(!spin_until([&]{ return prepared.load(std::memory_order_acquire) == 1; },
                     std::chrono::milliseconds(5000))) {
        fail("waiter thread never returned from prepare_wait");
      }

      if(ec->num_waiters() != 1) {
        fail("prepare_wait did not publish the waiter (num_waiters != 1)");
      }

      // notify strictly between prepare_wait and commit_wait
      switch(r % 3) {
        case 0:  ec->notify_one();  break;
        case 1:  ec->notify_all();  break;
        default: ec->notify_n(1);   break;
      }
      notified.store(1, std::memory_order_release);

      if(!spin_until([&]{ return done.load(std::memory_order_acquire) == 1; },
                     std::chrono::milliseconds(4000))) {
        fail("commit_wait blocked forever although the notify happened between "
             "prepare_wait and commit_wait (lost wake-up)");
      }

      w.join();

      if(ec->num_waiters() != 0) {
        fail("waiter count not restored after commit_wait returned "
             "(prepare_wait/commit_wait bookkeeping is unbalanced)");
      }

      delete ec;  // dtor asserts the waiter mask is clean
    }

    // -----------------------------------------------------------------------
    // Phase B: racy version of the same window with several waiters using the
    // documented protocol (predicate re-check + cancel_wait/commit_wait) and
    // randomized delays so the notify can land anywhere in the window.
    // -----------------------------------------------------------------------
    {
      const int NW = 3;
      auto* ec = new tf::AtomicNotifier(NW);

      std::atomic<int> flag{0};
      std::atomic<int> ready{0};
      std::atomic<int> fin{0};

      std::vector<std::thread> ts;
      ts.reserve(NW);

      for(int i=0; i<NW; ++i) {
        ts.emplace_back([&, i]{
          unsigned s = 2463534242u + 7919u*unsigned(i) + 104729u*unsigned(r);
          ready.fetch_add(1, std::memory_order_release);
          int guard = 0;
          while(flag.load() == 0) {
            ec->prepare_wait(i);
            if(flag.load()) {                 // predicate became true
              ec->cancel_wait(i);
              break;
            }
            // widen the prepare/commit window by a pseudo-random amount
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            burn(int(s % 512u));
            ec->commit_wait(i);
            if(++guard > 100000) {            // safety valve, never expected
              break;
            }
          }
          fin.fetch_add(1, std::memory_order_release);
        });
      }

      if(!spin_until([&]{ return ready.load(std::memory_order_acquire) == NW; },
                     std::chrono::milliseconds(5000))) {
        fail("waiter threads failed to start");
      }

      // give the waiters a chance to be inside the window / blocked
      std::this_thread::sleep_for(std::chrono::microseconds(30 + (r % 7) * 25));

      flag.store(1);                 // publish predicate (seq_cst)
      ec->notify_all();              // then notify

      if(!spin_until([&]{ return fin.load(std::memory_order_acquire) == NW; },
                     std::chrono::milliseconds(4000))) {
        fail("waiter(s) stuck in commit_wait after the predicate was set and "
             "notify_all() was issued (lost wake-up in the "
             "prepare_wait/commit_wait window)");
      }

      for(auto& t : ts) {
        t.join();
      }

      if(ec->num_waiters() != 0) {
        fail("waiter count not zero after all waiters completed "
             "(commit_wait/cancel_wait bookkeeping is unbalanced)");
      }

      delete ec;
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

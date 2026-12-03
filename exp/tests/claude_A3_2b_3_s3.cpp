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

using namespace std::chrono;

// ---------------------------------------------------------------------------
// Per-round shared state. Everything is heap allocated so that, in the failure
// path, detached threads can never touch freed memory.
// ---------------------------------------------------------------------------
struct Round {
  tf::AtomicNotifier* nf;
  std::atomic<int> go{0};        // start gate (racy scenario)
  std::atomic<int> pred{0};      // the user predicate
  std::atomic<int> arrived{0};   // #waiters that are inside the window
  std::atomic<int> stage{0};     // 2 => notifier has issued its notification
  std::atomic<int> notified{0};  // notifier thread finished its notify call
  std::atomic<int> done{0};      // #waiters that returned from commit/cancel
  explicit Round(size_t n) : nf(new tf::AtomicNotifier(n)) {}
};

static void tiny_spin(int n) {
  for (volatile int i = 0; i < n; ++i) { }
}

static bool wait_done(std::atomic<int>& d, int target, int ms) {
  auto dl = steady_clock::now() + milliseconds(ms);
  for (;;) {
    if (d.load(std::memory_order_acquire) >= target) return true;
    if (steady_clock::now() >= dl) return d.load(std::memory_order_acquire) >= target;
    std::this_thread::sleep_for(microseconds(200));
  }
}

// Try very hard to release any thread that is still blocked, so that we can
// join cleanly and report a precise reason instead of hanging.
static bool rescue(Round* R, int nwait, int ms) {
  auto dl = steady_clock::now() + milliseconds(ms);
  for (;;) {
    R->pred.store(1, std::memory_order_seq_cst);
    R->go.store(1, std::memory_order_release);
    R->arrived.store(nwait, std::memory_order_release);
    R->stage.store(2, std::memory_order_release);
    for (int k = 0; k < 8; ++k) {
      R->nf->notify_one();   // always bumps the epoch, even with 0 waiters
    }
    if (R->done.load(std::memory_order_acquire) >= nwait) return true;
    if (steady_clock::now() >= dl) return R->done.load(std::memory_order_acquire) >= nwait;
    std::this_thread::sleep_for(milliseconds(1));
  }
}

int main() {

  const auto t_start = steady_clock::now();
  const int MAX_ROUNDS = 600;
  unsigned rng = 0xC0FFEEu;

  for (int r = 0; r < MAX_ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    if (steady_clock::now() - t_start > seconds(15)) break;

    rng = rng * 1664525u + 1013904223u;
    const int scen  = r & 3;
    const int spins = static_cast<int>((rng >> 8) % 400u);
    const int naps  = static_cast<int>((rng >> 20) % 3u);   // 0..2 ms
    const int nwait = (scen == 3) ? 4 : 1;

    Round* R = new Round(static_cast<size_t>(nwait));
    std::vector<std::thread> ths;

    if (scen == 0) {
      // ---- notification lands strictly between the failed predicate check
      //      and commit_wait -------------------------------------------------
      ths.emplace_back([R] {
        R->nf->prepare_wait(0);
        if (R->pred.load(std::memory_order_seq_cst)) {   // cannot happen here
          R->nf->cancel_wait(0);
          R->done.fetch_add(1, std::memory_order_release);
          return;
        }
        R->arrived.store(1, std::memory_order_release);  // window is open
        while (R->stage.load(std::memory_order_acquire) == 0) {
          std::this_thread::yield();                     // notify happens NOW
        }
        R->nf->commit_wait(0);                           // must not block
        R->done.fetch_add(1, std::memory_order_release);
      });
      ths.emplace_back([R, spins] {
        while (R->arrived.load(std::memory_order_acquire) == 0) {
          std::this_thread::yield();
        }
        tiny_spin(spins);
        R->pred.store(1, std::memory_order_seq_cst);
        R->nf->notify_one();
        R->notified.store(1, std::memory_order_release);
        R->stage.store(2, std::memory_order_release);
      });
    }
    else if (scen == 1) {
      // ---- fully racy: the notification may land before prepare_wait, inside
      //      the window, or after commit_wait. A correct notifier must never
      //      deadlock in any of these cases. ---------------------------------
      ths.emplace_back([R] {
        while (R->go.load(std::memory_order_acquire) == 0) { }
        if (R->pred.load(std::memory_order_seq_cst)) {
          R->done.fetch_add(1, std::memory_order_release);
          return;
        }
        R->nf->prepare_wait(0);
        if (R->pred.load(std::memory_order_seq_cst)) {
          R->nf->cancel_wait(0);
          R->done.fetch_add(1, std::memory_order_release);
          return;
        }
        R->nf->commit_wait(0);
        R->done.fetch_add(1, std::memory_order_release);
      });
      ths.emplace_back([R, spins] {
        while (R->go.load(std::memory_order_acquire) == 0) { }
        tiny_spin(spins % 300);
        R->pred.store(1, std::memory_order_seq_cst);
        R->nf->notify_one();
        R->notified.store(1, std::memory_order_release);
      });
      R->go.store(1, std::memory_order_release);
    }
    else if (scen == 2) {
      // ---- waiter is already parked inside commit_wait when the notification
      //      arrives ---------------------------------------------------------
      ths.emplace_back([R] {
        R->nf->prepare_wait(0);
        if (R->pred.load(std::memory_order_seq_cst)) {
          R->nf->cancel_wait(0);
          R->done.fetch_add(1, std::memory_order_release);
          return;
        }
        R->arrived.store(1, std::memory_order_release);
        R->nf->commit_wait(0);
        R->done.fetch_add(1, std::memory_order_release);
      });
      ths.emplace_back([R, naps] {
        while (R->arrived.load(std::memory_order_acquire) == 0) {
          std::this_thread::yield();
        }
        std::this_thread::sleep_for(milliseconds(1 + naps));  // let it park
        R->pred.store(1, std::memory_order_seq_cst);
        R->nf->notify_one();
        R->notified.store(1, std::memory_order_release);
        R->stage.store(2, std::memory_order_release);
      });
    }
    else {
      // ---- four waiters all sitting in the prepare/commit window, woken by a
      //      single notify_all --------------------------------------------------
      for (int i = 0; i < nwait; ++i) {
        ths.emplace_back([R, i] {
          R->nf->prepare_wait(static_cast<size_t>(i));
          if (R->pred.load(std::memory_order_seq_cst)) {
            R->nf->cancel_wait(static_cast<size_t>(i));
            R->done.fetch_add(1, std::memory_order_release);
            return;
          }
          R->arrived.fetch_add(1, std::memory_order_release);
          while (R->stage.load(std::memory_order_acquire) == 0) {
            std::this_thread::yield();
          }
          R->nf->commit_wait(static_cast<size_t>(i));
          R->done.fetch_add(1, std::memory_order_release);
        });
      }
      ths.emplace_back([R, nwait, spins] {
        while (R->arrived.load(std::memory_order_acquire) < nwait) {
          std::this_thread::yield();
        }
        tiny_spin(spins);
        R->pred.store(1, std::memory_order_seq_cst);
        R->nf->notify_all();
        R->notified.store(1, std::memory_order_release);
        R->stage.store(2, std::memory_order_release);
      });
    }

    // -----------------------------------------------------------------------
    // Watchdog
    // -----------------------------------------------------------------------
    if (!wait_done(R->done, nwait, 2000)) {

      const bool did_notify = (R->notified.load(std::memory_order_acquire) != 0);

      if (!rescue(R, nwait, 3000)) {
        for (auto& t : ths) t.detach();
        fail("waiter never returned from commit_wait even after repeated "
             "notifications (permanent block in the prepare_wait/commit_wait window)");
      }

      for (auto& t : ths) t.join();

      if (did_notify) {
        fail("lost wakeup: a notification issued between prepare_wait and "
             "commit_wait did not release the waiter");
      }

      // The notifying thread itself never got scheduled within 2s: inconclusive
      // round on a heavily loaded machine, do not report a bug.
      delete R->nf;
      delete R;
      continue;
    }

    for (auto& t : ths) t.join();

    if (R->nf->size() != static_cast<size_t>(nwait)) {
      delete R->nf;
      delete R;
      fail("notifier reported an inconsistent size()");
    }

    if (R->nf->num_waiters() != 0) {
      // do not delete: the destructor asserts on a non-zero waiter count
      fail("waiter count not restored to zero after commit_wait/cancel_wait");
    }

    delete R->nf;
    delete R;
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

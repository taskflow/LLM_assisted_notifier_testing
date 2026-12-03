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
// This test attacks the two-phase wait protocol of tf::AtomicNotifier:
//
//    prepare_wait(w)          <-- waiter publishes itself + snapshots the epoch
//        ... WINDOW ...       <-- a notifier runs *here*
//    commit_wait(w)           <-- must NOT block: the epoch already moved on
//
// A notification that lands strictly inside that window must be observed by
// commit_wait (either the epoch changed, or the waiter must be woken).  If the
// notification is lost, commit_wait blocks forever -> detected by a timeout.
//
// Three scenarios per round:
//   (A) deterministic window, one waiter, notify_one
//   (B) deterministic window, several waiters, notify_all / notify_n
//   (C) randomized timing around the window, canonical protocol (also covers
//       the Dekker property: a notify that happens *before* prepare_wait must
//       be caught by the predicate re-check, never by a blocking commit_wait)
//
// Notifier objects are intentionally leaked: destroying them would run the
// internal destructor assertion on the waiter bookkeeping, which is not what
// this test is about.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

inline clk::time_point deadline_after(double secs) {
  return clk::now() + std::chrono::microseconds(static_cast<long long>(secs * 1e6));
}

// active spin (used inside worker threads) until a >= target
bool spin_until_ge(std::atomic<int>& a, int target, double secs) {
  auto dl = deadline_after(secs);
  unsigned c = 0;
  while(a.load(std::memory_order_seq_cst) < target) {
    if((++c & 0xFFu) == 0u) {
      if(clk::now() > dl) return false;
      std::this_thread::yield();
    }
  }
  return true;
}

// sleeping poll (used by the main thread) until a >= target
bool sleep_until_ge(std::atomic<int>& a, int target, double secs) {
  auto dl = deadline_after(secs);
  while(a.load(std::memory_order_seq_cst) < target) {
    if(clk::now() > dl) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  return true;
}

inline void busy(unsigned n) {
  volatile unsigned x = 0;
  for(unsigned i = 0; i < n; ++i) x = x + 1u;
}

// (A) one waiter, notify_one strictly inside the prepare/commit window -------
void scenario_window_single(int round) {

  auto* nt = new tf::AtomicNotifier(1);

  std::atomic<int> pred{0}, prepared{0}, notified{0}, done{0};

  std::thread waiter([&]{
    if(pred.load(std::memory_order_seq_cst) != 0) {     // fast path (not taken)
      done.store(1, std::memory_order_seq_cst);
      return;
    }
    nt->prepare_wait(0);
    prepared.store(1, std::memory_order_seq_cst);

    // ---- window is open: let the notifier run right here ----
    if(!spin_until_ge(notified, 1, 3.0)) {
      // could not build the interleaving (should not happen) - clean bail out
      nt->cancel_wait(0);
      done.store(1, std::memory_order_seq_cst);
      return;
    }
    // ---- the notification has already been issued ----
    nt->commit_wait(0);                                  // must return at once
    std::atomic_thread_fence(std::memory_order_seq_cst);

    if(!spin_until_ge(pred, 1, 1.0)) {
      fail("AtomicNotifier: commit_wait returned but the predicate published "
           "before notify_one is not visible to the woken waiter");
    }
    done.store(1, std::memory_order_seq_cst);
  });

  std::thread notifier([&]{
    if(!spin_until_ge(prepared, 1, 3.0)) return;         // waiter never armed
    pred.store(1, std::memory_order_seq_cst);
    nt->notify_one();
    notified.store(1, std::memory_order_seq_cst);
  });

  if(!sleep_until_ge(done, 1, 6.0)) {
    std::fprintf(stderr, "round %d: single waiter stuck in commit_wait\n", round);
    fail("AtomicNotifier: notify_one issued between prepare_wait and "
         "commit_wait was lost; commit_wait blocked forever");
  }

  waiter.join();
  notifier.join();
  // nt intentionally leaked
}

// (B) several waiters, all inside the window, woken by notify_all / notify_n -
void scenario_window_multi(int round, int nw, bool use_notify_n) {

  auto* nt = new tf::AtomicNotifier(static_cast<size_t>(nw));

  std::atomic<int> pred{0}, prepared{0}, notified{0}, done{0};

  std::vector<std::thread> ts;
  ts.reserve(static_cast<size_t>(nw));

  for(int i = 0; i < nw; ++i) {
    ts.emplace_back([&, i]{
      if(pred.load(std::memory_order_seq_cst) != 0) {
        done.fetch_add(1, std::memory_order_seq_cst);
        return;
      }
      nt->prepare_wait(static_cast<size_t>(i));
      prepared.fetch_add(1, std::memory_order_seq_cst);

      // ---- window open for every waiter simultaneously ----
      if(!spin_until_ge(notified, 1, 3.0)) {
        nt->cancel_wait(static_cast<size_t>(i));
        done.fetch_add(1, std::memory_order_seq_cst);
        return;
      }
      nt->commit_wait(static_cast<size_t>(i));
      std::atomic_thread_fence(std::memory_order_seq_cst);

      if(!spin_until_ge(pred, 1, 1.0)) {
        fail("AtomicNotifier: commit_wait returned but the predicate published "
             "before the notification is not visible (multi-waiter)");
      }
      done.fetch_add(1, std::memory_order_seq_cst);
    });
  }

  std::thread notifier([&]{
    if(!spin_until_ge(prepared, nw, 3.0)) return;  // waiters never all armed
    pred.store(1, std::memory_order_seq_cst);
    if(use_notify_n) {
      nt->notify_n(static_cast<size_t>(nw));
    }
    else {
      nt->notify_all();
    }
    notified.store(1, std::memory_order_seq_cst);
  });

  if(!sleep_until_ge(done, nw, 6.0)) {
    std::fprintf(stderr, "round %d: %d/%d waiters finished (notify_%s)\n",
                 round, done.load(), nw, use_notify_n ? "n" : "all");
    fail("AtomicNotifier: notification issued between prepare_wait and "
         "commit_wait failed to wake all waiters; commit_wait blocked forever");
  }

  for(auto& t : ts) t.join();
  notifier.join();
  // nt intentionally leaked
}

// (C) randomized timing around the window, canonical wait protocol -----------
void scenario_race(int round, unsigned delay) {

  auto* nt = new tf::AtomicNotifier(1);

  std::atomic<int> pred{0}, go{0}, done{0};

  std::thread waiter([&]{
    if(!spin_until_ge(go, 1, 3.0)) { done.store(1, std::memory_order_seq_cst); return; }
    if(pred.load(std::memory_order_seq_cst) == 0) {
      nt->prepare_wait(0);
      if(pred.load(std::memory_order_seq_cst) != 0) {
        nt->cancel_wait(0);
      }
      else {
        nt->commit_wait(0);
      }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if(!spin_until_ge(pred, 1, 1.0)) {
      fail("AtomicNotifier: waiter resumed without observing the predicate "
           "published before the notification");
    }
    done.store(1, std::memory_order_seq_cst);
  });

  std::thread notifier([&]{
    if(!spin_until_ge(go, 1, 3.0)) return;
    busy(delay);                       // slide the notify across the window
    pred.store(1, std::memory_order_seq_cst);
    nt->notify_one();
  });

  go.store(1, std::memory_order_seq_cst);

  if(!sleep_until_ge(done, 1, 6.0)) {
    std::fprintf(stderr, "round %d: race waiter stuck (delay=%u)\n", round, delay);
    fail("AtomicNotifier: lost wakeup - waiter blocked in commit_wait although "
         "the predicate was set and notify_one was called");
  }

  waiter.join();
  notifier.join();
  // nt intentionally leaked
}

} // namespace

int main() {

  const double TIME_BUDGET = 8.0;   // seconds of test generation
  const int    MAX_ROUNDS  = 1000;

  const auto t0 = clk::now();
  auto elapsed = [&]{
    return std::chrono::duration<double>(clk::now() - t0).count();
  };

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    if(elapsed() > TIME_BUDGET) break;

    std::fprintf(stderr, "ROUND %d\n", r);

    // (A) deterministic prepare_wait -> notify_one -> commit_wait
    scenario_window_single(r);

    // (B) same window, but with several waiters at once
    scenario_window_multi(r, 4, (r % 2) == 0);

    // (C) randomized placement of the notify around the window
    for(int i = 0; i < 6; ++i) {
      unsigned d = static_cast<unsigned>(((r * 17 + i * 53) % 97) * 7);
      scenario_race(r, d);
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

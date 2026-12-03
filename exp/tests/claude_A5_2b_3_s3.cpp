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
// Test: interleave a notify() strictly inside the prepare_wait/commit_wait
// window of a waiter and require that commit_wait always returns.
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static constexpr size_t   NW    = 8;      // notifier capacity
static tf::AtomicNotifier* g_nf = nullptr; // intentionally leaked (see below)

static std::atomic<unsigned> g_sink{0};

static void spin_pause(unsigned n) {
  unsigned s = g_sink.load(std::memory_order_relaxed);
  for(unsigned i = 0; i < n; ++i) {
    s += i * 2654435761u;
  }
  g_sink.store(s, std::memory_order_relaxed);
}

enum WindowDelay { W_NONE = 0, W_SPIN, W_YIELD, W_SLEEP_US, W_SLEEP_MS };

static void window_delay(int m) {
  switch(m) {
    case W_NONE:                                                     break;
    case W_SPIN:     spin_pause(300);                                break;
    case W_YIELD:    std::this_thread::yield();                      break;
    case W_SLEEP_US: std::this_thread::sleep_for(std::chrono::microseconds(200)); break;
    default:         std::this_thread::sleep_for(std::chrono::milliseconds(2));   break;
  }
}

struct Round {
  std::atomic<unsigned> prepared {0};
  std::atomic<unsigned> finished {0};
  std::atomic<bool>     predicate{false};
  std::atomic<bool>     go       {false};
  std::atomic<bool>     notified {false};
};

// bounded wait for a counter to reach a target
static bool wait_until(std::atomic<unsigned>& v, unsigned target,
                       std::chrono::milliseconds budget) {
  auto dl = clk::now() + budget;
  for(;;) {
    if(v.load(std::memory_order_acquire) >= target) return true;
    if(clk::now() > dl)                             return false;
    spin_pause(100);
    std::this_thread::yield();
  }
}

static bool wait_flag(std::atomic<bool>& f, std::chrono::milliseconds budget) {
  auto dl = clk::now() + budget;
  for(;;) {
    if(f.load(std::memory_order_acquire)) return true;
    if(clk::now() > dl)                   return false;
    spin_pause(100);
    std::this_thread::yield();
  }
}

// A waiter: prepare_wait -> (publish "prepared") -> window -> commit_wait
static void waiter_fn(Round* r, size_t idx, int wd, bool do_cancel) {
  while(!r->go.load(std::memory_order_acquire)) {
    spin_pause(50);
  }

  g_nf->prepare_wait(idx);
  // publish that prepare_wait has fully completed; the notifier only acts
  // after observing this, so the notify is guaranteed to be inside the window
  r->prepared.fetch_add(1u, std::memory_order_release);

  if(do_cancel) {
    auto dl = clk::now() + std::chrono::milliseconds(500);
    while(!r->notified.load(std::memory_order_acquire) && clk::now() < dl) {
      spin_pause(50);
    }
    g_nf->cancel_wait(idx);
  }
  else {
    window_delay(wd);          // widen / shift the window
    g_nf->commit_wait(idx);    // must return: a notify happened after prepare
  }

  r->finished.fetch_add(1u, std::memory_order_release);
}

// The notifier side: publish predicate then notify, strictly inside the window
static void notifier_fn(Round* r, unsigned nwaiters, int kind, int pre) {
  while(r->prepared.load(std::memory_order_acquire) < nwaiters) {
    spin_pause(50);
  }
  if(pre) {
    std::this_thread::sleep_for(std::chrono::microseconds(500));
  }
  r->predicate.store(true, std::memory_order_release);
  switch(kind) {
    case 0:  g_nf->notify_one();            break;
    case 1:  g_nf->notify_all();            break;
    default: g_nf->notify_n(nwaiters);      break;
  }
  r->notified.store(true, std::memory_order_release);
}

int main() {

  // Leaked on purpose: if a waiter is stuck inside commit_wait we exit(1)
  // from fail() and must not run ~AtomicNotifier() (its assert would mask
  // the reported reason).
  g_nf = new tf::AtomicNotifier(NW);

  const auto global_deadline = clk::now() + std::chrono::seconds(15);
  const int  ROUNDS          = 600;

  for(int round = 1; round <= ROUNDS; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    if(clk::now() >= global_deadline) break;

    if(g_nf->num_waiters() != 0) {
      fail("stale waiter count at the beginning of a round "
           "(previous prepare/commit sequence leaked a waiter)");
    }

    const int scen = round % 12;

    Round r;
    std::vector<std::thread> ths;

    if(scen <= 6) {
      // ---- single waiter, notify delivered inside the window --------------
      const int wd   = scen % 5;   // where the waiter sits in the window
      const int kind = scen % 3;   // notify_one / notify_all / notify_n
      const int pre  = (scen == 6) ? 1 : 0;

      ths.emplace_back(waiter_fn,   &r, size_t(0), wd, false);
      ths.emplace_back(notifier_fn, &r, 1u, kind, pre);
      r.go.store(true, std::memory_order_release);

      if(!wait_until(r.finished, 1u, std::chrono::milliseconds(2000))) {
        fail("commit_wait never returned although a notify was issued after "
             "prepare_wait completed (lost wake-up in the "
             "prepare_wait/commit_wait window)");
      }
      for(auto& t : ths) t.join();
      if(g_nf->num_waiters() != 0) {
        fail("waiter count not restored to 0 after commit_wait returned");
      }
    }
    else if(scen == 7 || scen == 8) {
      // ---- several waiters in the window, single notify_all ---------------
      const unsigned W  = 4;
      const int      wd = (scen == 7) ? W_SLEEP_US : W_NONE;

      for(unsigned i = 0; i < W; ++i) {
        ths.emplace_back(waiter_fn, &r, size_t(i), wd, false);
      }
      ths.emplace_back(notifier_fn, &r, W, 1, 0);
      r.go.store(true, std::memory_order_release);

      if(!wait_until(r.finished, W, std::chrono::milliseconds(3000))) {
        fail("notify_all issued inside the prepare_wait/commit_wait window "
             "failed to wake all registered waiters");
      }
      for(auto& t : ths) t.join();
      if(g_nf->num_waiters() != 0) {
        fail("waiter count not restored to 0 after all commit_wait returned");
      }
    }
    else if(scen == 9) {
      // ---- main thread notifies, and inspects the window state ------------
      const unsigned W = 3;
      for(unsigned i = 0; i < W; ++i) {
        ths.emplace_back(waiter_fn, &r, size_t(i), W_SLEEP_MS, false);
      }
      r.go.store(true, std::memory_order_release);

      if(!wait_until(r.prepared, W, std::chrono::milliseconds(2000))) {
        fail("prepare_wait did not complete within 2s");
      }
      // all waiters are between prepare_wait and commit_wait here
      if(g_nf->num_waiters() != W) {
        fail("num_waiters() does not report the registered waiters while they "
             "are inside the prepare_wait/commit_wait window");
      }
      r.predicate.store(true, std::memory_order_release);
      g_nf->notify_all();
      r.notified.store(true, std::memory_order_release);

      if(!wait_until(r.finished, W, std::chrono::milliseconds(3000))) {
        fail("commit_wait never returned after a notify_all that was issued "
             "inside the prepare_wait/commit_wait window");
      }
      for(auto& t : ths) t.join();
      if(g_nf->num_waiters() != 0) {
        fail("waiter count not restored to 0 after commit_wait returned");
      }
    }
    else if(scen == 10) {
      // ---- cancel_wait racing with a notify inside the window ------------
      const unsigned W = 2;
      for(unsigned i = 0; i < W; ++i) {
        ths.emplace_back(waiter_fn, &r, size_t(i), W_NONE, true);
      }
      ths.emplace_back(notifier_fn, &r, W, 1, 0);
      r.go.store(true, std::memory_order_release);

      if(!wait_until(r.finished, W, std::chrono::milliseconds(2000))) {
        fail("cancel_wait did not complete after a notify was issued inside "
             "the prepare_wait/cancel_wait window");
      }
      for(auto& t : ths) t.join();
      if(g_nf->num_waiters() != 0) {
        fail("cancel_wait failed to release the waiter count");
      }
    }
    else {
      // ---- no notify at all: commit_wait must block, then be wakeable ----
      ths.emplace_back(waiter_fn, &r, size_t(0), W_NONE, false);
      r.go.store(true, std::memory_order_release);

      if(!wait_until(r.prepared, 1u, std::chrono::milliseconds(2000))) {
        fail("prepare_wait did not complete within 2s");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
      if(r.finished.load(std::memory_order_acquire) != 0) {
        fail("commit_wait returned although no notification was ever issued");
      }
      if(g_nf->num_waiters() != 1) {
        fail("num_waiters() does not report the blocked waiter");
      }
      r.predicate.store(true, std::memory_order_release);
      g_nf->notify_one();
      r.notified.store(true, std::memory_order_release);

      if(!wait_until(r.finished, 1u, std::chrono::milliseconds(2000))) {
        fail("commit_wait never returned after notify_one woke the blocked "
             "waiter");
      }
      for(auto& t : ths) t.join();
      if(g_nf->num_waiters() != 0) {
        fail("waiter count not restored to 0 after commit_wait returned");
      }
    }

    // sanity: the notify flag must have been observed by now in every
    // scenario that used a notifier (cheap consistency check)
    if(scen != 11 && !wait_flag(r.notified, std::chrono::milliseconds(1000))) {
      // not a notifier bug per se; just make sure the helper thread finished
      // before Round goes out of scope
      fail("internal: notify step did not complete (unexpected stall)");
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

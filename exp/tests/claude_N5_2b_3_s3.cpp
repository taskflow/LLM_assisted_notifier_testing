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
// test below
// ---------------------------------------------------------------------------
#include <array>

using clk = std::chrono::steady_clock;

// bounded wait for a counter to reach a target; returns false on timeout
static bool wait_for(std::atomic<int>& f, int target, int ms) {
  auto t0 = clk::now();
  while(f.load(std::memory_order_acquire) < target) {
    if(clk::now() - t0 > std::chrono::milliseconds(ms)) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  return true;
}

static void do_notify(tf::NonblockingNotifier& nf, int kind) {
  switch(kind) {
    case 0:  nf.notify_one();  break;
    case 1:  nf.notify_n(1);   break;
    case 2:  nf.notify_all();  break;
    default: nf.notify_one();  break;
  }
}

// ---------------------------------------------------------------------------
// Phase 1: the notify lands strictly between the post-prepare_wait re-check
//          and commit_wait().  commit_wait() must return (already notified).
// ---------------------------------------------------------------------------
static void phase_handshake(int kind) {

  tf::NonblockingNotifier nf(2);

  std::atomic<int> pred{0}, ready{0}, notified{0}, done{0}, badpred{0};

  std::thread waiter([&]{
    if(pred.load() != 0) {        // first (optimistic) predicate check
      done.store(1, std::memory_order_release);
      return;
    }
    nf.prepare_wait(0);
    if(pred.load() != 0) {        // re-check: still false at this point
      nf.cancel_wait(0);
      done.store(1, std::memory_order_release);
      return;
    }
    // we are now inside the prepare_wait -> commit_wait window
    ready.store(1, std::memory_order_release);
    while(notified.load(std::memory_order_acquire) == 0) {
      std::this_thread::yield();
    }
    // the notifier has fully completed its notify while we sat in the window
    nf.commit_wait(0);            // must NOT park: the epoch has advanced
    if(pred.load() == 0) badpred.store(1, std::memory_order_release);
    done.store(1, std::memory_order_release);
  });

  std::thread notifier([&]{
    while(ready.load(std::memory_order_acquire) == 0) {
      std::this_thread::yield();
    }
    pred.store(1);                // set the predicate ...
    do_notify(nf, kind);          // ... then notify (waiter is a pre-waiter)
    notified.store(1, std::memory_order_release);
  });

  if(!wait_for(done, 1, 4000)) {
    fail("commit_wait() parked forever although the notification was issued "
         "inside the prepare_wait/commit_wait window (lost wake-up)");
  }
  notifier.join();
  waiter.join();

  if(badpred.load() != 0) {
    fail("commit_wait() returned but the predicate written before the notify "
         "was not visible to the waiter");
  }
  if(nf.num_waiters() != 0) {
    fail("a waiter is still registered as committed after being notified");
  }
}

// ---------------------------------------------------------------------------
// Phase 2: the notify lands between prepare_wait() and the re-check, so the
//          waiter must see the predicate and cancel_wait() must return.
// ---------------------------------------------------------------------------
static void phase_cancel(int kind) {

  tf::NonblockingNotifier nf(2);

  std::atomic<int> pred{0}, ready{0}, notified{0}, done{0}, badpred{0};

  std::thread waiter([&]{
    nf.prepare_wait(0);
    ready.store(1, std::memory_order_release);
    while(notified.load(std::memory_order_acquire) == 0) {
      std::this_thread::yield();
    }
    if(pred.load() == 0) badpred.store(1, std::memory_order_release);
    nf.cancel_wait(0);            // must return promptly
    done.store(1, std::memory_order_release);
  });

  std::thread notifier([&]{
    while(ready.load(std::memory_order_acquire) == 0) {
      std::this_thread::yield();
    }
    pred.store(1);
    do_notify(nf, kind);
    notified.store(1, std::memory_order_release);
  });

  if(!wait_for(done, 1, 4000)) {
    fail("cancel_wait() blocked forever after a notification issued inside "
         "the prepare_wait/commit_wait window");
  }
  notifier.join();
  waiter.join();

  if(badpred.load() != 0) {
    fail("predicate written before notify_* was not visible to a pre-waiter");
  }
  if(nf.num_waiters() != 0) {
    fail("a waiter is still registered as committed after cancel_wait()");
  }
}

// ---------------------------------------------------------------------------
// Phase 3: two threads sit in the window; one notify_one() is issued before
//          both call commit_wait().  At least one must come back immediately,
//          and a subsequent notify_all() must release the other one.
// ---------------------------------------------------------------------------
static void phase_two_prewaiters() {

  tf::NonblockingNotifier nf(2);

  std::atomic<int> ready{0}, go{0}, ret{0};

  auto body = [&](size_t wid) {
    nf.prepare_wait(wid);
    ready.fetch_add(1, std::memory_order_release);
    while(go.load(std::memory_order_acquire) == 0) {
      std::this_thread::yield();
    }
    nf.commit_wait(wid);
    ret.fetch_add(1, std::memory_order_release);
  };

  std::thread t0(body, 0);
  std::thread t1(body, 1);

  if(!wait_for(ready, 2, 4000)) {
    fail("prepare_wait() did not complete within the time limit");
  }

  nf.notify_one();                 // fired while both threads are in the window
  go.store(1, std::memory_order_release);

  if(!wait_for(ret, 1, 4000)) {
    fail("no waiter returned from commit_wait() although notify_one() was "
         "issued inside the prepare_wait/commit_wait window (lost wake-up)");
  }

  nf.notify_all();                 // release the remaining (committed) waiter
  if(!wait_for(ret, 2, 4000)) {
    fail("notify_all() failed to wake a waiter that committed right after a "
         "notify_one() consumed in the prepare_wait/commit_wait window");
  }

  t0.join();
  t1.join();

  if(nf.num_waiters() != 0) {
    fail("waiters remain committed after notify_all()");
  }
}

// ---------------------------------------------------------------------------
// Phase 4: stress the same window. Waiters advertise that they are inside the
//          window; the producer publishes work and notifies exactly then.
// ---------------------------------------------------------------------------
static void phase_race(int round, int kind) {

  constexpr size_t W = 4;

  tf::NonblockingNotifier nf(W);

  std::atomic<int>       work{0};
  std::atomic<int>       stopf{0};
  std::atomic<long long> consumed{0};
  std::atomic<long long> produced{0};
  std::atomic<int>       finished{0};
  std::array<std::atomic<int>, W> window{};

  auto waiter = [&](size_t wid, unsigned seed) {
    unsigned rng = seed | 1u;
    auto rnd = [&]{ rng = rng * 1664525u + 1013904223u; return (rng >> 16); };

    for(;;) {
      // try to consume one work item
      int v = work.load(std::memory_order_acquire);
      bool got = false;
      while(v > 0) {
        if(work.compare_exchange_weak(v, v - 1,
              std::memory_order_acq_rel, std::memory_order_acquire)) {
          got = true;
          break;
        }
      }
      if(got) {
        consumed.fetch_add(1, std::memory_order_relaxed);
        continue;
      }

      // exit only when production stopped and everything has been drained
      if(stopf.load() != 0 && work.load() == 0) break;

      nf.prepare_wait(wid);
      window[wid].store(1, std::memory_order_release);   // widen the window
      unsigned k = rnd() % 6;
      for(unsigned i = 0; i < k; ++i) std::this_thread::yield();

      bool bail = (work.load() > 0) || (stopf.load() != 0);   // re-check
      window[wid].store(0, std::memory_order_release);

      if(bail) {
        nf.cancel_wait(wid);
      }
      else {
        nf.commit_wait(wid);
      }
    }
    finished.fetch_add(1, std::memory_order_release);
  };

  std::vector<std::thread> ws;
  for(size_t i = 0; i < W; ++i) {
    ws.emplace_back(waiter, i, static_cast<unsigned>(round * 131 + i * 17 + 3));
  }

  std::thread prod([&]{
    unsigned rng = static_cast<unsigned>(round) * 2654435761u + 7u;
    auto rnd = [&]{ rng = rng * 1664525u + 1013904223u; return (rng >> 16); };
    for(int i = 0; i < 300; ++i) {
      // try to hit the prepare_wait -> commit_wait window of some waiter
      for(int s = 0; s < 1500; ++s) {
        bool any = false;
        for(size_t j = 0; j < W; ++j) {
          if(window[j].load(std::memory_order_acquire)) { any = true; break; }
        }
        if(any) break;
        std::this_thread::yield();
      }
      work.fetch_add(1, std::memory_order_release);   // publish the predicate
      produced.fetch_add(1, std::memory_order_relaxed);
      switch(kind) {
        case 0:  nf.notify_one();  break;
        case 1:  nf.notify_n(1);   break;
        case 2:  nf.notify_n(2);   break;
        default: nf.notify_all();  break;
      }
      if((rnd() & 7u) == 0) std::this_thread::yield();
    }
  });

  prod.join();

  stopf.store(1);        // no more producers from here on
  nf.notify_all();       // single wake-up: a correct notifier needs no retry

  if(!wait_for(finished, static_cast<int>(W), 6000)) {
    fail("waiter(s) never returned: a notification issued in the "
         "prepare_wait/commit_wait window was lost (hang)");
  }

  for(auto& t : ws) t.join();

  if(consumed.load() != produced.load()) {
    fail("work items were published but never consumed: a wake-up was lost "
         "in the prepare_wait/commit_wait window");
  }
  if(work.load() != 0) {
    fail("work remained undrained after all waiters exited");
  }
  if(nf.num_waiters() != 0) {
    fail("waiters remain committed after the final notify_all()");
  }
}

int main() {

  auto t0 = clk::now();

  for(int round = 1; round <= 100000; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    phase_handshake(round % 3);
    phase_cancel(round % 3);
    phase_two_prewaiters();
    phase_race(round, round % 4);

    if(clk::now() - t0 > std::chrono::seconds(12)) break;
  }

  return 0;
}

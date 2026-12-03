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

using clk = std::chrono::steady_clock;

static volatile int g_sink = 0;
static void spin_pause(int n) {
  for (int i = 0; i < n; ++i) g_sink = g_sink + i;
}

// ---------------------------------------------------------------------------
// One round: many interleavings of a notifier call inside the
// prepare_wait -> commit_wait window, followed by a quiescent check that
// commit_wait really parks (and really consumes its pre-waiter slot).
// ---------------------------------------------------------------------------
static void round_body(int r, clk::time_point deadline) {

  tf::NonblockingNotifier ec(4);

  std::atomic<int> pred{0}, ready{0}, done{0}, lost{0};

  const int ITERS = 32;

  for (int k = 0; k < ITERS && clk::now() < deadline; ++k) {

    pred.store(0, std::memory_order_seq_cst);
    ready.store(0, std::memory_order_seq_cst);
    done.store(0, std::memory_order_seq_cst);
    lost.store(0, std::memory_order_seq_cst);

    const int wdelay  = ((k * 7)  + (r * 3))  % 7;   // widen the window
    const int ndelay  = ((k * 11) + (r * 5))  % 7;   // when the notify lands
    const int variant = (k + r) % 3;

    // ---- waiter: canonical two-phase protocol ----------------------------
    std::thread waiter([&]{
      const size_t wid = 0;
      for (;;) {
        if (pred.load(std::memory_order_seq_cst)) break;
        ec.prepare_wait(wid);
        ready.store(1, std::memory_order_seq_cst);   // we are inside the window
        spin_pause(wdelay * 64);                     // let the notifier in
        if (pred.load(std::memory_order_seq_cst)) {
          ec.cancel_wait(wid);
          break;
        }
        ec.commit_wait(wid);
        // after being released, give the predicate store a chance to become
        // visible before (legitimately) re-entering the protocol
        for (int i = 0; i < 2000 && pred.load(std::memory_order_seq_cst) == 0; ++i) {
          spin_pause(32);
        }
      }
      done.store(1, std::memory_order_seq_cst);
    });

    // ---- notifier: fires inside the window -------------------------------
    std::thread notifier([&]{
      while (ready.load(std::memory_order_seq_cst) == 0) spin_pause(4);
      spin_pause(ndelay * 48);
      pred.store(1, std::memory_order_seq_cst);      // predicate first ...
      switch (variant) {                             // ... then notify
        case 0:  ec.notify_one(); break;
        case 1:  ec.notify_n(1);  break;
        default: ec.notify_all(); break;
      }

      // The waiter must come back on its own.
      auto t0 = clk::now();
      while (done.load(std::memory_order_seq_cst) == 0) {
        if (clk::now() - t0 > std::chrono::seconds(2)) { lost.store(1); break; }
        std::this_thread::yield();
      }

      // Never hang: force-release a stuck waiter so we can join and report.
      auto t1 = clk::now();
      while (done.load(std::memory_order_seq_cst) == 0) {
        ec.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (clk::now() - t1 > std::chrono::seconds(5)) {
          fail("waiter stuck in the prepare_wait -> commit_wait transition: "
               "repeated notify_all() could not release it");
        }
      }
    });

    waiter.join();
    notifier.join();

    if (lost.load(std::memory_order_seq_cst)) {
      fail("lost wake-up: a notify issued between prepare_wait() and "
           "commit_wait() did not release the waiter within 2s");
    }
  }

  // ---- phase 2: quiescent notifier -------------------------------------
  // No notification is outstanding and nobody else is in the protocol, so
  // prepare_wait() + commit_wait() MUST register a committed waiter and park.
  {
    std::atomic<int> cdone{0};
    std::thread t([&]{
      ec.prepare_wait(1);
      ec.commit_wait(1);
      cdone.store(1, std::memory_order_seq_cst);
    });

    bool early = false, committed = false;
    auto t0 = clk::now();
    while (clk::now() - t0 < std::chrono::seconds(3)) {
      if (cdone.load(std::memory_order_seq_cst)) { early = true; break; }
      if (ec.num_waiters() >= 1)                 { committed = true; break; }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    if (early) {
      t.join();
      fail("commit_wait() returned although no notification was ever issued: "
           "the wait is dropped in the prepare_wait -> commit_wait transition");
    }

    if (!committed) {
      auto t1 = clk::now();
      while (cdone.load(std::memory_order_seq_cst) == 0) {
        ec.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (clk::now() - t1 > std::chrono::seconds(5)) {
          fail("commit_wait() never completed and notify_all() could not "
               "release it (corrupted pre-waiter/epoch accounting)");
        }
      }
      t.join();
      fail("commit_wait() did not register the thread as a committed waiter "
           "(num_waiters()==0 for 3s) after prepare_wait -> commit_wait");
    }

    // Committed and parked: one notify must wake exactly this waiter.
    ec.notify_one();
    bool late = false;
    auto t2 = clk::now();
    while (cdone.load(std::memory_order_seq_cst) == 0) {
      if (clk::now() - t2 > std::chrono::seconds(2)) { late = true; break; }
      std::this_thread::yield();
    }

    if (late) {
      auto t3 = clk::now();
      while (cdone.load(std::memory_order_seq_cst) == 0) {
        ec.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (clk::now() - t3 > std::chrono::seconds(5)) {
          fail("committed waiter could not be woken at all");
        }
      }
      t.join();
      fail("notify_one() failed to wake the committed waiter within 2s");
    }

    t.join();
  }
}

int main() {

  const auto start    = clk::now();
  const auto deadline = start + std::chrono::seconds(20);
  const int  MAX_ROUNDS = 500;

  for (int r = 1; r <= MAX_ROUNDS; ++r) {
    if (clk::now() >= deadline) break;
    std::fprintf(stderr, "ROUND %d\n", r);
    round_body(r, deadline);
  }

  return 0;
}

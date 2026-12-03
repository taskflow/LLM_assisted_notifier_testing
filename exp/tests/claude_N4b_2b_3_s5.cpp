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

using clk = std::chrono::steady_clock;

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#else
  std::this_thread::yield();
#endif
}

struct Spinner {
  unsigned c = 0;
  inline void step() {
    if((++c & 1023u) == 0) std::this_thread::yield();
    else                   cpu_relax();
  }
};

// ---------------------------------------------------------------------------
// Phase A: deterministic handshake around the prepare_wait -> commit_wait window
//
//  waiter                                  notifier
//  ------                                  --------
//  items = 0; notify_started = 0
//  prepare_wait(0)
//  recheck predicate (items == 0)
//  window = i+1  ------------------------> sees window == i+1
//  [mode 0] go straight to commit_wait     [mode 0] sleep 2ms, waiter must be PARKED
//  [mode 1] wait for notify_started        [mode 1] notify immediately (lands in window)
//  [mode 2] no delay (pure race)           [mode 2] notify immediately
//  commit_wait(0)                          items = 1; notify_started = 1; notify_*()
//  must have been notified                 notify_done = i+1
//
// Invariant used for detection: the notifier is the ONLY source of notifications
// and it publishes notify_started *before* touching the notifier state. Hence a
// return from commit_wait() with notify_started == 0 means the waiter never
// waited at all.
// ---------------------------------------------------------------------------
static void phase_a() {

  const uint64_t ITERS = 30;

  // intentionally leaked: we never want ~NonblockingNotifier's assertion to
  // pre-empt our own diagnosis
  tf::NonblockingNotifier* nf = new tf::NonblockingNotifier(4);

  std::atomic<uint64_t> window{0};
  std::atomic<uint64_t> committing{0};
  std::atomic<uint64_t> notify_done{0};
  std::atomic<int>      items{0};
  std::atomic<int>      notify_started{0};
  std::atomic<uint64_t> progress{0};
  std::atomic<bool>     waiter_done{false};
  std::atomic<bool>     notifier_done{false};

  std::thread waiter([&]{
    for(uint64_t i=0; i<ITERS; ++i) {

      const int mode = int(i % 3);

      items.store(0, std::memory_order_seq_cst);
      notify_started.store(0, std::memory_order_seq_cst);

      nf->prepare_wait(0);

      if(items.load(std::memory_order_seq_cst) != 0) {
        // cannot happen with this handshake, but stay protocol-correct
        nf->cancel_wait(0);
      }
      else {
        // we are now inside the prepare_wait -> commit_wait window
        window.store(i+1, std::memory_order_seq_cst);

        if(mode == 1) {
          // let the notifier land its notification strictly inside the window
          auto t0 = clk::now();
          Spinner sp;
          while(notify_started.load(std::memory_order_seq_cst) == 0 &&
                clk::now() - t0 < std::chrono::milliseconds(50)) {
            sp.step();
          }
        }

        committing.store(i+1, std::memory_order_seq_cst);
        nf->commit_wait(0);

        if(notify_started.load(std::memory_order_seq_cst) == 0) {
          // tolerate a tiny propagation delay, then declare the bug
          bool ok = false;
          auto t0 = clk::now();
          while(clk::now() - t0 < std::chrono::microseconds(200)) {
            if(notify_started.load(std::memory_order_seq_cst) != 0) { ok = true; break; }
            cpu_relax();
          }
          if(!ok) {
            fail("commit_wait() returned although no notifier call had been issued yet: "
                 "the waiter did not park inside the prepare_wait->commit_wait window");
          }
        }
      }

      // release the notifier also on the (unexpected) cancel path
      window.store(i+1, std::memory_order_seq_cst);

      Spinner sp;
      while(notify_done.load(std::memory_order_acquire) != i+1) sp.step();

      progress.fetch_add(1, std::memory_order_relaxed);
    }
    waiter_done.store(true, std::memory_order_release);
  });

  std::thread notifier([&]{
    for(uint64_t i=0; i<ITERS; ++i) {

      const int mode = int(i % 3);

      // wait until the waiter is inside the window
      {
        auto t0 = clk::now();
        Spinner sp;
        while(window.load(std::memory_order_seq_cst) != i+1) {
          if(clk::now() - t0 > std::chrono::seconds(2)) {
            // waiter is stuck somewhere; let the watchdog report it
            notifier_done.store(true, std::memory_order_release);
            return;
          }
          sp.step();
        }
      }

      if(mode == 0) {
        // give the waiter ample time to reach commit_wait() and park
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        if(committing.load(std::memory_order_seq_cst) == i+1) {
          // no notification has been issued at all, so the waiter MUST be parked
          bool parked = false;
          auto t1 = clk::now();
          while(clk::now() - t1 < std::chrono::seconds(1)) {
            if(nf->num_waiters() >= 1) { parked = true; break; }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
          }
          if(!parked) {
            fail("waiter is neither parked nor notified: commit_wait() failed to register "
                 "the waiter after prepare_wait()");
          }
        }
      }

      // publish predicate, then notify (notifier call inside the window)
      items.store(1, std::memory_order_seq_cst);
      notify_started.store(1, std::memory_order_seq_cst);

      switch(i % 4) {
        case 0:  nf->notify_one();  break;
        case 1:  nf->notify_all();  break;
        case 2:  nf->notify_n(1);   break;
        default: nf->notify_n(16);  break;   // >= size -> notify_all
      }

      notify_done.store(i+1, std::memory_order_release);
    }
    notifier_done.store(true, std::memory_order_release);
  });

  // watchdog (main thread)
  uint64_t last = 0;
  auto t_last  = clk::now();
  auto t_begin = clk::now();
  while(!(waiter_done.load(std::memory_order_acquire) &&
          notifier_done.load(std::memory_order_acquire))) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    uint64_t p = progress.load(std::memory_order_relaxed);
    if(p != last) { last = p; t_last = clk::now(); }
    else if(clk::now() - t_last > std::chrono::milliseconds(2500)) {
      fail("phase A stalled: a waiter never returned from commit_wait() even though a "
           "notifier call was made inside the prepare_wait->commit_wait window (lost wake-up)");
    }
    if(clk::now() - t_begin > std::chrono::seconds(6)) {
      fail("phase A did not finish in time (suspected lost wake-up / deadlock)");
    }
  }

  waiter.join();
  notifier.join();
}

// ---------------------------------------------------------------------------
// Phase B: multi-waiter stress with random delays placed inside the
// prepare_wait -> commit_wait window while a producer keeps notifying.
// ---------------------------------------------------------------------------
static void phase_b() {

  const size_t W = 3;
  const int    P = 300;

  tf::NonblockingNotifier* nf = new tf::NonblockingNotifier(W);   // leaked on purpose

  std::atomic<int>    items{0};
  std::atomic<int>    consumed{0};
  std::atomic<bool>   stop{false};
  std::atomic<size_t> exited{0};

  std::vector<std::thread> ws;
  ws.reserve(W);
  for(size_t wid=0; wid<W; ++wid) {
    ws.emplace_back([&, wid]{
      uint64_t k = wid * 131u + 7u;
      for(;;) {
        // try to grab an item
        int v = items.load(std::memory_order_seq_cst);
        bool took = false;
        while(v > 0) {
          if(items.compare_exchange_weak(v, v-1, std::memory_order_seq_cst,
                                                 std::memory_order_seq_cst)) {
            took = true;
            break;
          }
        }
        if(took) { consumed.fetch_add(1, std::memory_order_relaxed); continue; }

        if(stop.load(std::memory_order_seq_cst)) break;

        nf->prepare_wait(wid);

        k = k * 1103515245u + 12345u;
        unsigned s1 = unsigned((k >> 16) & 31u);
        for(unsigned t=0; t<s1; ++t) cpu_relax();          // inside the window

        if(items.load(std::memory_order_seq_cst) > 0 ||
           stop.load(std::memory_order_seq_cst)) {
          nf->cancel_wait(wid);
          continue;
        }

        unsigned s2 = unsigned((k >> 21) & 31u);
        for(unsigned t=0; t<s2; ++t) cpu_relax();          // still inside the window

        nf->commit_wait(wid);
      }
      exited.fetch_add(1, std::memory_order_release);
    });
  }

  std::thread prod([&]{
    for(int p=0; p<P; ++p) {
      items.fetch_add(1, std::memory_order_seq_cst);
      if     (p % 16 == 15) nf->notify_all();
      else if(p %  7 ==  3) nf->notify_n(2);
      else                  nf->notify_one();
      if(p % 24 == 0) std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    // drain: keep notifying so that a correct implementation always finishes
    auto t0 = clk::now();
    while(consumed.load(std::memory_order_relaxed) < P &&
          clk::now() - t0 < std::chrono::seconds(2)) {
      nf->notify_all();
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    stop.store(true, std::memory_order_seq_cst);
    t0 = clk::now();
    while(exited.load(std::memory_order_acquire) < W &&
          clk::now() - t0 < std::chrono::seconds(2)) {
      nf->notify_all();
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  });

  auto t0 = clk::now();
  while(exited.load(std::memory_order_acquire) < W) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    if(clk::now() - t0 > std::chrono::seconds(6)) {
      fail("phase B stalled: waiter(s) never woke up from commit_wait() despite repeated "
           "notifier calls (lost wake-up in the prepare_wait->commit_wait window)");
    }
  }

  prod.join();
  for(auto& t : ws) t.join();

  if(consumed.load(std::memory_order_relaxed) != P) {
    fail("phase B: published work was never consumed - a notification issued in the "
         "prepare_wait->commit_wait window was lost");
  }
}

// ---------------------------------------------------------------------------

int main() {
  const auto t_start = clk::now();
  for(int round = 1; round <= 400; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    phase_a();
    phase_b();
    if(clk::now() - t_start > std::chrono::seconds(12)) break;
  }
  return 0;
}

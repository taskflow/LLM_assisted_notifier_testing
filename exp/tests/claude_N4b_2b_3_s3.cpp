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
// helpers
// ---------------------------------------------------------------------------
using clk = std::chrono::steady_clock;
static clk::time_point g_t0;

static double secs() {
  return std::chrono::duration<double>(clk::now() - g_t0).count();
}
static void nap(int us) {
  std::this_thread::sleep_for(std::chrono::microseconds(us));
}
static double dmin(double a, double b) { return a < b ? a : b; }

// ---------------------------------------------------------------------------
// Phase A: a notifier call is interleaved *inside* the prepare_wait /
//          commit_wait window.  The waiter re-checked the predicate before the
//          notifier stored it (a legal interleaving), therefore it proceeds to
//          commit_wait().  Because the notification was issued after
//          prepare_wait(), commit_wait() must NOT block.
// ---------------------------------------------------------------------------
static void phaseA(int round) {

  tf::NonblockingNotifier nb(4);

  std::atomic<int> pred{0};
  std::atomic<int> stage{0};   // 1: waiter inside the window, 2: notifier done
  std::atomic<int> done{0};

  std::thread w([&]{
    const size_t wid = 0;
    if(pred.load(std::memory_order_seq_cst)) {   // cannot happen (main waits)
      done.store(1, std::memory_order_seq_cst);
      return;
    }
    nb.prepare_wait(wid);
    // re-check of the predicate happens *here*, before main stores it
    int p = pred.load(std::memory_order_seq_cst);
    stage.store(1, std::memory_order_seq_cst);            // open the window
    while(stage.load(std::memory_order_seq_cst) != 2) {   // notifier runs now
      std::this_thread::yield();
    }
    if(p) nb.cancel_wait(wid);
    else  nb.commit_wait(wid);                            // must not block
    done.store(1, std::memory_order_seq_cst);
  });

  while(stage.load(std::memory_order_seq_cst) != 1 &&
        done.load(std::memory_order_seq_cst) == 0) {
    std::this_thread::yield();
  }

  if(done.load(std::memory_order_seq_cst) == 0) {
    pred.store(1, std::memory_order_seq_cst);
    switch(round % 3) {
      case 0:  nb.notify_one();  break;
      case 1:  nb.notify_n(1);   break;
      default: nb.notify_all();  break;
    }
    stage.store(2, std::memory_order_seq_cst);
  }

  for(int i=0; i<30000 && done.load(std::memory_order_seq_cst)==0; ++i) {
    nap(100);   // up to ~3s
  }
  if(done.load(std::memory_order_seq_cst) == 0) {
    fail("commit_wait() never returned although a notification was issued "
         "after prepare_wait() (lost wake-up in the prepare_wait/commit_wait window)");
  }
  w.join();
}

// ---------------------------------------------------------------------------
// Phase B: no notification at all is issued in the window.  commit_wait()
//          must therefore turn the pre-wait ticket into a committed waiter and
//          park.  If it returns early it silently consumed / leaked its own
//          ticket, which breaks the protocol (and swallows future notifies).
// ---------------------------------------------------------------------------
static void phaseB() {

  tf::NonblockingNotifier nb(4);

  std::atomic<int> in{0};
  std::atomic<int> ret{0};

  std::thread w([&]{
    const size_t wid = 0;
    nb.prepare_wait(wid);
    in.store(1, std::memory_order_seq_cst);
    nb.commit_wait(wid);                       // must park: nobody notified
    ret.store(1, std::memory_order_seq_cst);
  });

  while(in.load(std::memory_order_seq_cst) == 0) std::this_thread::yield();

  bool parked = false;
  for(int i=0; i<20000; ++i) {                 // up to ~2s
    if(ret.load(std::memory_order_seq_cst)) {
      fail("commit_wait() returned although no notifier ran between "
           "prepare_wait() and commit_wait() (pre-wait ticket dropped instead "
           "of being committed)");
    }
    if(nb.num_waiters() == 1) { parked = true; break; }
    nap(100);
  }
  if(!parked) {
    std::fprintf(stderr, "note: waiter not observed parked yet (scheduling)\n");
  }

  nb.notify_one();
  for(int i=0; i<30000 && ret.load(std::memory_order_seq_cst)==0; ++i) nap(100);
  if(ret.load(std::memory_order_seq_cst) == 0) {
    fail("notify_one() failed to wake a committed waiter");
  }
  w.join();
}

// ---------------------------------------------------------------------------
// Phase D: notifier interleaved in the window, waiter takes the cancel_wait()
//          path.  Afterwards a *fresh* waiter parks and a single notify_one()
//          must wake it.  If the interleaved notification left a phantom
//          pre-waiter in the state, that notify_one() gets swallowed.
// ---------------------------------------------------------------------------
static void phaseD() {

  tf::NonblockingNotifier nb(4);

  std::atomic<int> pred{0};
  std::atomic<int> stage{0};
  std::atomic<int> done{0};

  std::thread w1([&]{
    nb.prepare_wait(0);
    stage.store(1, std::memory_order_seq_cst);            // window open
    while(stage.load(std::memory_order_seq_cst) != 2) std::this_thread::yield();
    if(pred.load(std::memory_order_seq_cst)) nb.cancel_wait(0);
    else                                     nb.commit_wait(0);
    done.store(1, std::memory_order_seq_cst);
  });

  while(stage.load(std::memory_order_seq_cst) != 1) std::this_thread::yield();
  pred.store(1, std::memory_order_seq_cst);
  nb.notify_one();                                        // inside the window
  stage.store(2, std::memory_order_seq_cst);

  for(int i=0; i<30000 && done.load(std::memory_order_seq_cst)==0; ++i) nap(100);
  if(done.load(std::memory_order_seq_cst) == 0) {
    fail("cancel_wait()/commit_wait() blocked after a notification issued "
         "inside the prepare_wait/commit_wait window");
  }
  w1.join();

  // ---- the notifier state must be clean again -----------------------------
  std::atomic<int> in{0};
  std::atomic<int> ret{0};
  std::thread w2([&]{
    nb.prepare_wait(1);
    in.store(1, std::memory_order_seq_cst);
    nb.commit_wait(1);
    ret.store(1, std::memory_order_seq_cst);
  });

  while(in.load(std::memory_order_seq_cst) == 0) std::this_thread::yield();

  for(int i=0; i<20000; ++i) {
    if(ret.load(std::memory_order_seq_cst)) {
      fail("commit_wait() returned without any notification (pre-wait ticket "
           "consumed by commit_wait itself)");
    }
    if(nb.num_waiters() == 1) break;
    nap(100);
  }

  nb.notify_one();
  for(int i=0; i<30000 && ret.load(std::memory_order_seq_cst)==0; ++i) nap(100);
  if(ret.load(std::memory_order_seq_cst) == 0) {
    fail("a single notify_one() did not wake the committed waiter - the "
         "notification was swallowed by a leaked pre-waiter created in the "
         "prepare_wait/commit_wait window");
  }
  w2.join();
}

// ---------------------------------------------------------------------------
// Phase C: unsynchronised stress.  Producer publishes items and notifies;
//          consumers use the documented two-phase protocol.  A dropped
//          notification in the prepare_wait/commit_wait window leaves items
//          unconsumed with every consumer asleep.
// ---------------------------------------------------------------------------
static void phaseC() {

  const size_t NC    = 4;
  const int    TOTAL = 2000;

  tf::NonblockingNotifier nb(NC);

  std::atomic<int> queue{0}, consumed{0}, stop{0}, finished{0};

  std::vector<std::thread> ts;
  for(size_t i=0; i<NC; ++i) {
    ts.emplace_back([&, i]{
      for(;;) {
        bool got = false;
        int q = queue.load(std::memory_order_seq_cst);
        while(q > 0) {
          if(queue.compare_exchange_weak(q, q-1, std::memory_order_seq_cst)) {
            got = true;
            break;
          }
        }
        if(got) { consumed.fetch_add(1, std::memory_order_seq_cst); continue; }
        if(stop.load(std::memory_order_seq_cst)) break;

        nb.prepare_wait(i);
        if(queue.load(std::memory_order_seq_cst) > 0 ||
           stop.load(std::memory_order_seq_cst)) {
          nb.cancel_wait(i);
          continue;
        }
        nb.commit_wait(i);
      }
      finished.fetch_add(1, std::memory_order_seq_cst);
    });
  }

  for(int k=0; k<TOTAL; ++k) {
    queue.fetch_add(1, std::memory_order_seq_cst);
    nb.notify_one();
  }

  double dl = dmin(secs() + 8.0, 23.0);
  while(consumed.load(std::memory_order_seq_cst) < TOTAL) {
    if(secs() > dl) {
      fail("published items stayed unconsumed while all waiters were asleep - "
           "a notification issued between prepare_wait() and commit_wait() was lost");
    }
    nap(200);
  }

  stop.store(1, std::memory_order_seq_cst);
  nb.notify_all();
  double dl2 = dmin(secs() + 5.0, 24.0);
  while(finished.load(std::memory_order_seq_cst) < (int)NC) {
    if(secs() > dl2) {
      fail("waiters were not released at shutdown (notify_all did not wake all waiters)");
    }
    nb.notify_all();
    nap(500);
  }

  for(auto& t : ts) t.join();
}

// ---------------------------------------------------------------------------
int main() {

  g_t0 = clk::now();

  int round = 0;

  for(int r=0; r<200; ++r) {
    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);
    phaseA(round);
    phaseB();
    phaseD();
    if(secs() > 12.0) break;
  }

  for(int r=0; r<4; ++r) {
    if(secs() > 18.0) break;
    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);
    phaseC();
  }

  std::fprintf(stderr, "no bug detected\n");
  return 0;
}

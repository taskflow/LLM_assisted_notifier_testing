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
// Test: interleave a notifier call inside the prepare_wait -> commit_wait window
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

constexpr int NW = 3;                 // number of waiter slots / waiter threads

struct Ctl {
  tf::NonblockingNotifier* nf {nullptr};

  std::atomic<uint64_t> round        {0};   // round ticket (waiters spin on it)
  std::atomic<int>      nparticipants{1};   // waiters taking part this round
  std::atomic<int>      pred         {0};   // the user predicate
  std::atomic<int>      inwin        {0};   // #waiters inside prepare/commit window
  std::atomic<int>      done         {0};   // #waiter threads done with the round
  std::atomic<int>      spin         {0};   // window width (busy iterations)
  std::atomic<int>      ywin         {0};   // yield inside the window?
  std::atomic<int>      bad_pred     {0};   // predicate invisible after wake-up
  std::atomic<bool>     quit         {false};
};

inline void burn(int n) {
  volatile int s = 0;
  for(int i=0; i<n; ++i) { s = s + i; }
}

void waiter_body(Ctl* c, size_t wid) {

  uint64_t last = 0;

  for(;;) {

    uint64_t r;
    while((r = c->round.load(std::memory_order_acquire)) == last) {
      std::this_thread::yield();
    }
    last = r;

    if(c->quit.load(std::memory_order_relaxed)) {
      return;
    }

    if(static_cast<int>(wid) < c->nparticipants.load(std::memory_order_relaxed)) {

      // ---- the canonical two-phase waiting protocol --------------------
      if(c->pred.load(std::memory_order_seq_cst) == 0) {

        c->nf->prepare_wait(wid);

        // we are now inside the critical prepare_wait -> commit_wait window
        c->inwin.fetch_add(1, std::memory_order_seq_cst);

        if(c->ywin.load(std::memory_order_relaxed)) {
          std::this_thread::yield();          // widen the window a lot
        }
        burn(c->spin.load(std::memory_order_relaxed) + static_cast<int>(wid)*13);

        if(c->pred.load(std::memory_order_seq_cst) != 0) {
          c->nf->cancel_wait(wid);
        }
        else {
          // The notifier stored the predicate before notifying; hence this
          // thread must not be able to stay parked forever.
          c->nf->commit_wait(wid);

          // We only return from commit_wait because a notification was
          // delivered, and the predicate was stored before that notification.
          int k = 0;
          while(c->pred.load(std::memory_order_seq_cst) == 0) {
            if(++k > 2000000) {
              c->bad_pred.store(1, std::memory_order_relaxed);
              break;
            }
          }
        }
      }
      // -----------------------------------------------------------------
    }

    c->done.fetch_add(1, std::memory_order_release);
  }
}

} // namespace

int main() {

  tf::NonblockingNotifier nf(NW);

  Ctl c;
  c.nf = &nf;

  std::vector<std::thread> ts;
  for(int i=0; i<NW; ++i) {
    ts.emplace_back(waiter_body, &c, static_cast<size_t>(i));
  }

  const auto  start      = clk::now();
  const int   MAXROUNDS  = 20000;
  const auto  BUDGET     = std::chrono::milliseconds(10000);
  const auto  STUCK      = std::chrono::milliseconds(3000);
  const auto  RESCUE     = std::chrono::milliseconds(1500);

  for(int r=1; r<=MAXROUNDS; ++r) {

    if(clk::now() - start > BUDGET) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    const int mode = r % 6;

    // number of participants; #notifications issued below is >= #participants,
    // so with a correct notifier every participant must be released.
    int np;
    switch(mode) {
      case 0:  np = 1; break;
      case 1:  np = NW; break;
      case 2:  np = 2; break;
      case 3:  np = 2; break;
      case 4:  np = NW; break;
      default: np = NW; break;
    }

    c.nparticipants.store(np, std::memory_order_relaxed);
    c.pred.store(0, std::memory_order_relaxed);
    c.inwin.store(0, std::memory_order_relaxed);
    c.done.store(0, std::memory_order_relaxed);
    c.spin.store((r * 37) % 400, std::memory_order_relaxed);
    c.ywin.store(((r % 5) == 0) ? 1 : 0, std::memory_order_relaxed);

    c.round.fetch_add(1, std::memory_order_release);   // start the round

    // ---- wait until the waiter(s) are inside the prepare/commit window ----
    int target;
    switch((r / 6) % 3) {
      case 0:  target = np;                     break;  // all inside
      case 1:  target = 1;                      break;  // only the first one
      default: target = (np > 1) ? np - 1 : 1;  break;
    }
    if((r % 8) == 0) {
      target = 0;   // occasionally notify before anybody entered the window
    }

    {
      auto w0 = clk::now();
      while(c.inwin.load(std::memory_order_seq_cst) < target) {
        if(clk::now() - w0 > std::chrono::milliseconds(200)) {
          break;   // not a failure: waiter will simply take the cancel path
        }
        std::this_thread::yield();
      }
    }

    // a small jitter so the notification lands at different points of the
    // prepare_wait -> commit_wait transition (before/after the recheck,
    // during the epoch/ticket resolution, or while parking).
    burn((r * 17) % 220);

    // ---- notifier side: set predicate, then notify -----------------------
    c.pred.store(1, std::memory_order_seq_cst);

    switch(mode) {
      case 0: nf.notify_one();                                break;
      case 1: nf.notify_all();                                break;
      case 2: nf.notify_n(2);                                 break;
      case 3: nf.notify_one(); nf.notify_one();               break;
      case 4: nf.notify_n(NW);                                break;
      default:
        for(int k=0; k<NW; ++k) nf.notify_one();
        break;
    }

    // ---- every waiter must come back ------------------------------------
    auto t0 = clk::now();
    while(c.done.load(std::memory_order_acquire) < NW) {

      if(clk::now() - t0 > STUCK) {

        bool rescued = false;
        auto t1 = clk::now();
        while(clk::now() - t1 < RESCUE) {
          nf.notify_all();
          if(c.done.load(std::memory_order_acquire) >= NW) {
            rescued = true;
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        if(rescued) {
          fail("lost wake-up: a waiter notified inside the "
               "prepare_wait/commit_wait window stayed blocked until an extra "
               "notify_all() released it");
        }
        fail("waiter never returned from the prepare_wait/commit_wait protocol "
             "although the predicate was set before notifying (deadlock or "
             "livelock in the epoch/ticket resolution)");
      }

      std::this_thread::yield();
    }

    if(c.bad_pred.load(std::memory_order_relaxed)) {
      fail("commit_wait() returned but the predicate stored before notify() "
           "was not observable by the woken waiter");
    }

    if(nf.num_waiters() != 0) {
      fail("num_waiters() != 0 after every waiter completed the round");
    }
  }

  c.quit.store(true, std::memory_order_release);
  c.round.fetch_add(1, std::memory_order_release);
  for(auto& t : ts) {
    t.join();
  }

  return 0;
}

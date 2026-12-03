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

namespace {

using clk = std::chrono::steady_clock;

// A waiter may only re-enter the prepare_wait/commit_wait protocol after it has
// been released by a notification.  Per round the number of notifications is at
// most a few hundred (P notifies + one release notify_all + <=200 rescue
// notify_all calls), so anything beyond this bound means commit_wait returned
// without any notification at all (i.e. it never blocks).
constexpr long MAX_PROTOCOL_ITERS = 5000;

std::atomic<int> g_failing{0};

[[noreturn]] void report(const char* why) {
  if(g_failing.exchange(1) == 0) {
    fail(why);
  }
  for(;;) {  // let the first reporter terminate the process
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

struct Ctx {
  tf::NonblockingNotifier* nt {nullptr};
  int      NW   {1};
  int      mode {0};
  unsigned seed {1};
  std::atomic<int> pred      {0};   // user predicate: number of available items
  std::atomic<int> inwindow  {0};   // waiters that entered the wait window
  std::atomic<int> notified  {0};   // notifier finished issuing its notifications
  std::atomic<int> finished  {0};   // waiters that consumed an item and left
  std::atomic<int> window_ok {0};   // notifier saw every waiter inside the window
};

bool try_consume(std::atomic<int>& pred) {
  int v = pred.load(std::memory_order_seq_cst);
  while(v > 0) {
    if(pred.compare_exchange_weak(v, v - 1, std::memory_order_seq_cst,
                                            std::memory_order_seq_cst)) {
      return true;
    }
  }
  return false;
}

// Canonical waiter loop of the two-phase protocol.  Each waiter consumes
// exactly one item and then leaves.
void waiter_fn(Ctx* c, size_t wid) {

  unsigned rs = c->seed + 2654435761u * static_cast<unsigned>(wid + 1);
  long iters = 0;

  for(;;) {

    if(++iters > MAX_PROTOCOL_ITERS) {
      report("commit_wait never blocks: a waiter cycled through "
             "prepare_wait/commit_wait thousands of times although no "
             "notification was ever issued for it");
    }

    if(try_consume(c->pred)) break;

    c->nt->prepare_wait(wid);

    if(try_consume(c->pred)) {
      c->nt->cancel_wait(wid);
      break;
    }

    // ---- we are now inside the prepare_wait -> commit_wait window ----
    c->inwindow.fetch_add(1, std::memory_order_seq_cst);

    if(c->mode == 0) {
      // let the notifier complete its notification strictly inside the window
      auto dl = clk::now() + std::chrono::milliseconds(300);
      while(c->notified.load(std::memory_order_acquire) == 0 && clk::now() < dl) {
        std::this_thread::yield();
      }
    }
    else if(c->mode == 1) {
      // random jitter: notification may land anywhere in the window
      rs = rs * 1103515245u + 12345u;
      unsigned n = (rs >> 17) % 400u;
      volatile unsigned sink = 0;
      for(unsigned k = 0; k < n; ++k) sink = sink + k;
    }
    // mode 2: commit immediately -> notification races with commit_wait

    c->nt->commit_wait(wid);
    // ---- window closed ----
  }

  c->finished.fetch_add(1, std::memory_order_release);
}

// Publishes P items and issues exactly P notifications while every waiter is
// sitting between prepare_wait() and commit_wait().
void producer_fn(Ctx* c, int P, int kind) {

  auto dl = clk::now() + std::chrono::milliseconds(1000);
  while(c->inwindow.load(std::memory_order_seq_cst) < c->NW && clk::now() < dl) {
    std::this_thread::yield();
  }
  if(c->inwindow.load(std::memory_order_seq_cst) >= c->NW) {
    c->window_ok.store(1, std::memory_order_release);
  }

  c->pred.fetch_add(P, std::memory_order_seq_cst);

  if(kind == 0) {
    for(int i = 0; i < P; ++i) c->nt->notify_one();
  }
  else if(kind == 1) {
    c->nt->notify_n(static_cast<size_t>(P));
  }
  else {
    c->nt->notify_all();
  }

  c->notified.store(1, std::memory_order_release);
}

// 0: everybody finished, 1: only after rescue notifications, 2: stuck forever
int wait_finish(Ctx* c) {

  auto dl = clk::now() + std::chrono::milliseconds(1500);
  int spins = 0;
  while(c->finished.load(std::memory_order_acquire) < c->NW) {
    if(clk::now() > dl) break;
    if(++spins < 2000) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  if(c->finished.load(std::memory_order_acquire) >= c->NW) return 0;

  // there is always at least one unconsumed item left for every stuck waiter,
  // so a working notifier must be able to release them here
  for(int k = 0; k < 200 && c->finished.load(std::memory_order_acquire) < c->NW; ++k) {
    c->nt->notify_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return (c->finished.load(std::memory_order_acquire) >= c->NW) ? 1 : 2;
}

} // namespace

int main() {

  const auto t0     = clk::now();
  const auto budget = std::chrono::milliseconds(10000);
  const int  NWs[4] = {1, 2, 4, 3};

  int round = 0;

  while(round < 3000 && clk::now() - t0 < budget) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    int  NW    = NWs[round & 3];
    int  mode  = round % 3;
    bool typeB = (NW >= 2) && ((round % 2) == 0);
    int  P     = NW;
    int  kind  = round % 3;

    if(typeB) {
      // partial notification: only P of the NW waiters in the window are woken
      P    = 1 + ((round / 2) % (NW - 1));
      kind = (round / 2) % 2;   // notify_one xP  or  notify_n(P)
    }

    Ctx* c = new Ctx();
    c->nt   = new tf::NonblockingNotifier(static_cast<size_t>(NW));
    c->NW   = NW;
    c->mode = mode;
    c->seed = 7777u * static_cast<unsigned>(round) + 13u;

    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(NW) + 1);
    for(int i = 0; i < NW; ++i) {
      ths.emplace_back(waiter_fn, c, static_cast<size_t>(i));
    }
    ths.emplace_back(producer_fn, c, P, kind);

    bool okB = false;

    if(typeB) {
      const int want = NW - P;   // waiters that must end up blocked
      auto dl = clk::now() + std::chrono::milliseconds(2000);
      for(;;) {
        int    f  = c->finished.load(std::memory_order_acquire);
        size_t nw = c->nt->num_waiters();
        if(f > P) {
          report("more waiters resumed than the number of notifications issued "
                 "while they were between prepare_wait and commit_wait");
        }
        if(f == P && nw == static_cast<size_t>(want)) { okB = true; break; }
        if(clk::now() > dl) break;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
      if(!okB && c->window_ok.load(std::memory_order_acquire) == 1) {
        report("partial notification inside the prepare_wait/commit_wait window: "
               "the un-notified waiters did not end up blocked in commit_wait "
               "(wrong number of committed waiters)");
      }
      // release the remaining waiters
      c->pred.fetch_add(NW - P, std::memory_order_seq_cst);
      c->nt->notify_all();
    }

    const bool conclusive =
      (c->window_ok.load(std::memory_order_acquire) == 1) || okB;

    int r = wait_finish(c);

    if(r == 2) {
      report("waiter never resumed: a notification issued in the "
             "prepare_wait/commit_wait window was lost and even repeated "
             "notify_all() could not release the waiter");
    }
    if(r == 1 && conclusive) {
      report("lost wake-up: a waiter notified between prepare_wait and "
             "commit_wait stayed blocked and only resumed after an extra "
             "rescue notify_all()");
    }

    for(auto& t : ths) t.join();

    if(c->pred.load(std::memory_order_seq_cst) != 0) {
      report("predicate was not fully consumed by the waiters");
    }
    if(c->finished.load(std::memory_order_acquire) != NW) {
      report("not all waiters completed the wait protocol");
    }

    delete c->nt;   // internal assertion checks that no state leaked
    delete c;
  }

  return 0;
}

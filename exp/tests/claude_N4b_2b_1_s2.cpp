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
// Lost-wakeup stress test for tf::NonblockingNotifier
//
// Structure of one "committed" round:
//   1. every worker thread enters prepare_wait() + commit_wait() with a
//      predicate that is *always* false, so it must park;
//   2. the main thread spins on num_waiters() until *all* NW threads are
//      committed waiters (fully parked) -- no notification is issued before
//      that point, which removes every benign race from the expected count;
//   3. the main thread issues a notification that must release exactly K
//      threads, and verifies (with timeouts) that exactly K threads return
//      from commit_wait(), no more and no fewer;
//   4. the remaining NW-K waiters are released with notify_all() and must all
//      come back.
//
// Every 6th round additionally runs a racy producer/consumer burst in which
// prepare_wait()/commit_wait() run concurrently with notify_one(); a lost
// wakeup there shows up as a deadlock, which is caught by a timeout.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>

using namespace std::chrono;

namespace {

constexpr size_t   NW         = 8;     // number of waiter threads
constexpr uint64_t MAX_ROUNDS = 800;   // hard bound on the number of rounds
constexpr long     TOKENS     = 256;   // tokens produced in a race round

constexpr int MODE_COMMIT = 0;
constexpr int MODE_RACE   = 1;
constexpr int MODE_STOP   = 2;

struct Shared {
  tf::NonblockingNotifier notifier{NW};

  std::atomic<uint64_t> round_id {0};
  std::atomic<int>      mode     {MODE_COMMIT};

  // committed-waiter round
  std::atomic<size_t>   woke     {0};

  // racy round
  std::atomic<long>     tokens   {0};
  std::atomic<long>     consumed {0};
  std::atomic<int>      quit     {0};
  std::atomic<size_t>   finished {0};
};

// intentionally leaked: fail() calls std::exit() while threads may still be
// parked, and we must not run ~NonblockingNotifier() in that situation.
Shared* g = nullptr;

inline void backoff(int& n) {
  if(++n < 128) {
    std::this_thread::yield();
  }
  else {
    n = 0;
    std::this_thread::sleep_for(microseconds(50));
  }
}

void worker(size_t wid) {

  uint64_t local = 0;

  for(;;) {

    // wait for the main thread to open a new round
    int s = 0;
    while(g->round_id.load(std::memory_order_acquire) == local) {
      backoff(s);
    }
    local = g->round_id.load(std::memory_order_acquire);

    const int m = g->mode.load(std::memory_order_relaxed);

    if(m == MODE_STOP) {
      return;
    }

    if(m == MODE_COMMIT) {
      // predicate is false by construction -> this thread MUST park and it
      // must only ever return because of an explicit notification.
      g->notifier.prepare_wait(wid);
      g->notifier.commit_wait(wid);
      g->woke.fetch_add(1, std::memory_order_release);
    }
    else {
      for(;;) {
        // try to consume a token
        long t = g->tokens.load(std::memory_order_seq_cst);
        bool got = false;
        while(t > 0) {
          if(g->tokens.compare_exchange_weak(t, t - 1,
                                             std::memory_order_seq_cst,
                                             std::memory_order_seq_cst)) {
            got = true;
            break;
          }
        }
        if(got) {
          g->consumed.fetch_add(1, std::memory_order_seq_cst);
          continue;
        }
        if(g->quit.load(std::memory_order_seq_cst)) {
          break;
        }
        g->notifier.prepare_wait(wid);
        if(g->tokens.load(std::memory_order_seq_cst) > 0 ||
           g->quit.load(std::memory_order_seq_cst)) {
          g->notifier.cancel_wait(wid);
          continue;
        }
        g->notifier.commit_wait(wid);
      }
      g->finished.fetch_add(1, std::memory_order_release);
    }
  }
}

void committed_round(uint64_t r) {

  g->woke.store(0, std::memory_order_relaxed);
  g->mode.store(MODE_COMMIT, std::memory_order_relaxed);
  g->round_id.fetch_add(1, std::memory_order_release);

  // ---- 1) force every thread into the committed waiter state --------------
  auto dl = steady_clock::now() + seconds(5);
  int  s  = 0;
  while(g->notifier.num_waiters() != NW) {
    if(g->woke.load(std::memory_order_acquire) != 0) {
      fail("commit_wait() returned before any notification was issued "
           "(broken wait protocol / spurious wakeup)");
    }
    if(steady_clock::now() > dl) {
      fail("timeout: threads never reached the committed waiter state "
           "(prepare_wait/commit_wait deadlock)");
    }
    backoff(s);
  }
  if(g->woke.load(std::memory_order_acquire) != 0) {
    fail("commit_wait() returned before any notification was issued "
         "(broken wait protocol / spurious wakeup)");
  }

  // ---- 2) notify a precise number of committed waiters --------------------
  size_t K = 0;
  switch(static_cast<int>(r % 6)) {
    case 0:  K = 1;      g->notifier.notify_one();                       break;
    case 1:  K = 1;      g->notifier.notify_n(K);                        break;
    case 2:  K = NW / 2; g->notifier.notify_n(K);                        break;
    case 3:  K = NW - 1; g->notifier.notify_n(K);                        break;
    case 4:  K = NW;     g->notifier.notify_all();                       break;
    default: K = 3;      for(size_t i = 0; i < K; ++i) g->notifier.notify_one(); break;
  }

  // ---- 3) exactly K threads must wake up ----------------------------------
  dl = steady_clock::now() + seconds(5);
  s  = 0;
  for(;;) {
    const size_t w = g->woke.load(std::memory_order_acquire);
    if(w > K) {
      fail("too many threads woke up: more waiters released than notified");
    }
    if(w == K) {
      break;
    }
    if(steady_clock::now() > dl) {
      fail("lost wakeup: fewer threads woke up than were notified "
           "(committed waiters left parked)");
    }
    backoff(s);
  }

  // grace period: nobody else is allowed to wake up
  std::this_thread::sleep_for(microseconds(200));
  if(g->woke.load(std::memory_order_acquire) != K) {
    fail("extra threads woke up after the expected wake count was reached");
  }

  // ---- 4) release the rest ------------------------------------------------
  if(K < NW) {
    g->notifier.notify_all();
    dl = steady_clock::now() + seconds(5);
    s  = 0;
    while(g->woke.load(std::memory_order_acquire) < NW) {
      if(steady_clock::now() > dl) {
        fail("lost wakeup: notify_all() failed to release all remaining "
             "committed waiters");
      }
      backoff(s);
    }
  }
  if(g->woke.load(std::memory_order_acquire) != NW) {
    fail("wake count mismatch at the end of a round");
  }
}

void race_round() {

  g->tokens.store(0, std::memory_order_relaxed);
  g->consumed.store(0, std::memory_order_relaxed);
  g->quit.store(0, std::memory_order_relaxed);
  g->finished.store(0, std::memory_order_relaxed);

  g->mode.store(MODE_RACE, std::memory_order_relaxed);
  g->round_id.fetch_add(1, std::memory_order_release);

  for(long i = 0; i < TOKENS; ++i) {
    g->tokens.fetch_add(1, std::memory_order_seq_cst);   // predicate first
    g->notifier.notify_one();                            // then notify
    if((i & 15) == 0) {
      std::this_thread::yield();
    }
  }

  auto dl = steady_clock::now() + seconds(5);
  int  s  = 0;
  while(g->consumed.load(std::memory_order_seq_cst) < TOKENS) {
    if(steady_clock::now() > dl) {
      fail("lost wakeup: consumers remain parked while work is available "
           "(notify raced with prepare_wait/commit_wait)");
    }
    backoff(s);
  }

  g->quit.store(1, std::memory_order_seq_cst);
  g->notifier.notify_all();

  dl = steady_clock::now() + seconds(5);
  s  = 0;
  while(g->finished.load(std::memory_order_acquire) < NW) {
    if(steady_clock::now() > dl) {
      fail("lost wakeup: consumers were not released by notify_all() at the "
           "end of a racy round");
    }
    backoff(s);
  }
}

} // namespace

int main() {

  g = new Shared();

  std::vector<std::thread> threads;   // local: std::exit() will not touch it
  threads.reserve(NW);
  for(size_t i = 0; i < NW; ++i) {
    threads.emplace_back(worker, i);
  }

  const auto global_deadline = steady_clock::now() + seconds(18);

  uint64_t r = 1;
  for(; r <= MAX_ROUNDS; ++r) {
    if(steady_clock::now() > global_deadline) {
      break;
    }
    std::fprintf(stderr, "ROUND %llu\n", static_cast<unsigned long long>(r));
    committed_round(r);
    if(r % 6 == 0) {
      race_round();
    }
  }

  g->mode.store(MODE_STOP, std::memory_order_relaxed);
  g->round_id.fetch_add(1, std::memory_order_release);
  for(auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "OK: no lost wakeup detected after %llu rounds\n",
               static_cast<unsigned long long>(r - 1));
  return 0;
}

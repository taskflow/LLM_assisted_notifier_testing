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
// Stress test for lost wakeups in tf::AtomicNotifier.
//
// Every round runs three phases with the same set of worker threads:
//
//  Phase A : all NW workers are driven into commit_wait() (verified through a
//            per-thread "I am about to block" counter *and* through
//            num_waiters()).  Only then the predicate is published and
//            notify_all() is issued.  Exactly NW workers must come back.
//
//  Phase B : all NW workers are driven into commit_wait() again, then K
//            tokens are published and notify_n(K) is issued.  Exactly K
//            workers must wake up and consume a token, and exactly NW-K
//            workers must still be registered as waiters afterwards.  The
//            remaining workers are then released with notify_all().
//
//  Phase C : a racy phase without any barrier: the main thread flips the
//            predicate at a round-dependent moment while the workers cycle
//            through prepare_wait / predicate-check / commit_wait.  This is
//            the classic Dekker window; a missing fence or a mis-ordered
//            state update shows up as a thread that never wakes again.
//
// Every wait in the main thread is bounded by a timeout, so a lost wakeup is
// reported as a detection instead of hanging the harness.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;

constexpr size_t NW          = 8;      // number of worker threads
constexpr int    MAX_ROUNDS  = 400;    // hard bound on rounds
constexpr int    TIME_BUDGET = 15;     // seconds spent on rounds at most

struct Shared {
  tf::AtomicNotifier* nf {nullptr};

  // phase A
  std::atomic<int> predA      {0};
  std::atomic<int> committedA {0};
  std::atomic<int> wokeA      {0};

  // phase B
  std::atomic<int> goB        {0};
  std::atomic<int> tokens     {0};
  std::atomic<int> consumed   {0};
  std::atomic<int> committedB {0};
  std::atomic<int> doneB      {0};
  std::atomic<int> finishedB  {0};

  // phase C
  std::atomic<int> goC        {0};
  std::atomic<int> predC      {0};
  std::atomic<int> wokeC      {0};
};

// bounded polling wait
template <typename Pred>
bool wait_for(Pred p, milliseconds tmo) {
  const auto deadline = clk::now() + tmo;
  int spins = 0;
  while(!p()) {
    if(clk::now() >= deadline) {
      return p();
    }
    if(++spins < 512) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
  return true;
}

void spin_until_flag(std::atomic<int>& flag) {
  int spins = 0;
  while(flag.load(std::memory_order_acquire) == 0) {
    if(++spins < 4096) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
}

// try to grab one token; returns true on success
bool try_take(Shared& S) {
  int t = S.tokens.load(std::memory_order_relaxed);
  while(t > 0) {
    if(S.tokens.compare_exchange_weak(
         t, t - 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
      S.consumed.fetch_add(1, std::memory_order_acq_rel);
      return true;
    }
  }
  return false;
}

void worker(Shared* Sp, size_t i) {

  Shared& S = *Sp;
  tf::AtomicNotifier& nf = *S.nf;

  //---------------------------------------------------------------- phase A
  {
    bool counted = false;
    while(S.predA.load(std::memory_order_seq_cst) == 0) {
      nf.prepare_wait(i);
      if(S.predA.load(std::memory_order_seq_cst) != 0) {
        nf.cancel_wait(i);
        break;
      }
      if(!counted) {                 // count each thread only once
        counted = true;
        S.committedA.fetch_add(1, std::memory_order_seq_cst);
      }
      nf.commit_wait(i);
    }
    S.wokeA.fetch_add(1, std::memory_order_seq_cst);
  }

  //---------------------------------------------------------------- phase B
  spin_until_flag(S.goB);
  {
    bool counted = false;
    for(;;) {
      if(try_take(S))                                  break;
      if(S.doneB.load(std::memory_order_seq_cst) != 0) break;

      nf.prepare_wait(i);
      if(try_take(S)) {
        nf.cancel_wait(i);
        break;
      }
      if(S.doneB.load(std::memory_order_seq_cst) != 0) {
        nf.cancel_wait(i);
        break;
      }
      if(!counted) {
        counted = true;
        S.committedB.fetch_add(1, std::memory_order_seq_cst);
      }
      nf.commit_wait(i);
    }
    S.finishedB.fetch_add(1, std::memory_order_seq_cst);
  }

  //---------------------------------------------------------------- phase C
  spin_until_flag(S.goC);
  {
    while(S.predC.load(std::memory_order_seq_cst) == 0) {
      nf.prepare_wait(i);
      if(S.predC.load(std::memory_order_seq_cst) != 0) {
        nf.cancel_wait(i);
        break;
      }
      nf.commit_wait(i);
    }
    S.wokeC.fetch_add(1, std::memory_order_seq_cst);
  }
}

} // namespace

int main() {

  const auto t0 = clk::now();

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    if(clk::now() - t0 > std::chrono::seconds(TIME_BUDGET)) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    const size_t K = 1 + static_cast<size_t>(round) % (NW - 1);  // 1 .. NW-1

    tf::AtomicNotifier nf(NW);
    Shared S;
    S.nf = &nf;

    std::vector<std::thread> ths;
    ths.reserve(NW);
    for(size_t i = 0; i < NW; ++i) {
      ths.emplace_back(worker, &S, i);
    }

    //------------------------------------------------------------- phase A
    if(!wait_for([&]{ return S.committedA.load(std::memory_order_seq_cst) == (int)NW; },
                 milliseconds(6000))) {
      std::fprintf(stderr, "committedA=%d expected=%zu\n",
                   S.committedA.load(), NW);
      fail("phase A: workers never reached the committed waiter state");
    }

    if(!wait_for([&]{ return nf.num_waiters() == NW; }, milliseconds(500))) {
      std::fprintf(stderr, "num_waiters=%zu expected=%zu\n", nf.num_waiters(), NW);
      fail("phase A: wrong registered waiter count before notify_all");
    }

    std::this_thread::sleep_for(milliseconds(2));   // let them settle in the futex

    if(S.wokeA.load(std::memory_order_seq_cst) != 0) {
      fail("phase A: a waiter left commit_wait before any notification");
    }

    S.predA.store(1, std::memory_order_seq_cst);
    nf.notify_all();

    if(!wait_for([&]{ return S.wokeA.load(std::memory_order_seq_cst) == (int)NW; },
                 milliseconds(4000))) {
      std::fprintf(stderr, "woke=%d expected=%zu (num_waiters=%zu)\n",
                   S.wokeA.load(), NW, nf.num_waiters());
      fail("phase A: lost wakeup - notify_all did not wake all committed waiters");
    }

    //------------------------------------------------------------- phase B
    S.goB.store(1, std::memory_order_release);

    if(!wait_for([&]{ return S.committedB.load(std::memory_order_seq_cst) == (int)NW; },
                 milliseconds(6000))) {
      std::fprintf(stderr, "committedB=%d expected=%zu\n", S.committedB.load(), NW);
      fail("phase B: workers never reached the committed waiter state");
    }

    if(!wait_for([&]{ return nf.num_waiters() == NW; }, milliseconds(500))) {
      std::fprintf(stderr, "num_waiters=%zu expected=%zu\n", nf.num_waiters(), NW);
      fail("phase B: wrong registered waiter count before notify_n "
           "(waiters not deregistered in commit_wait?)");
    }

    std::this_thread::sleep_for(milliseconds(2));

    if(S.consumed.load(std::memory_order_seq_cst) != 0) {
      fail("phase B: a waiter left commit_wait before any notification");
    }

    S.tokens.store((int)K, std::memory_order_seq_cst);
    nf.notify_n(K);

    if(!wait_for([&]{ return S.consumed.load(std::memory_order_seq_cst) == (int)K; },
                 milliseconds(4000))) {
      std::fprintf(stderr, "consumed=%d expected=%zu (num_waiters=%zu)\n",
                   S.consumed.load(), K, nf.num_waiters());
      fail("phase B: lost wakeup - notify_n woke fewer waiters than requested");
    }

    if(!wait_for([&]{ return S.finishedB.load(std::memory_order_seq_cst) == (int)K; },
                 milliseconds(1000))) {
      std::fprintf(stderr, "finishedB=%d expected=%zu\n", S.finishedB.load(), K);
      fail("phase B: wrong number of workers left the wait after notify_n");
    }

    if(!wait_for([&]{ return nf.num_waiters() == NW - K; }, milliseconds(1000))) {
      std::fprintf(stderr, "num_waiters=%zu expected=%zu (K=%zu)\n",
                   nf.num_waiters(), NW - K, K);
      fail("phase B: wrong registered waiter count after notify_n");
    }

    // release the remaining NW-K waiters
    S.doneB.store(1, std::memory_order_seq_cst);
    nf.notify_all();

    if(!wait_for([&]{ return S.finishedB.load(std::memory_order_seq_cst) == (int)NW; },
                 milliseconds(4000))) {
      std::fprintf(stderr, "finishedB=%d expected=%zu (num_waiters=%zu)\n",
                   S.finishedB.load(), NW, nf.num_waiters());
      fail("phase B: lost wakeup - remaining waiters were not released by notify_all");
    }

    if(!wait_for([&]{ return nf.num_waiters() == 0; }, milliseconds(1000))) {
      std::fprintf(stderr, "num_waiters=%zu expected=0\n", nf.num_waiters());
      fail("phase B: waiter count did not return to zero after all waiters woke");
    }

    //------------------------------------------------------------- phase C
    S.goC.store(1, std::memory_order_release);

    // round dependent delay so that the predicate flip lands in different
    // places of the prepare_wait / commit_wait window
    {
      const int mode = round % 4;
      if(mode == 0) {
        // no delay at all
      }
      else if(mode == 1) {
        volatile int sink = 0;
        const int spin = (round * 613) % 20000;
        for(int s = 0; s < spin; ++s) sink = sink + s;
        (void)sink;
      }
      else if(mode == 2) {
        std::this_thread::yield();
      }
      else {
        std::this_thread::sleep_for(std::chrono::microseconds(50 + (round % 7) * 30));
      }
    }

    S.predC.store(1, std::memory_order_seq_cst);
    nf.notify_all();

    if(!wait_for([&]{ return S.wokeC.load(std::memory_order_seq_cst) == (int)NW; },
                 milliseconds(4000))) {
      std::fprintf(stderr, "wokeC=%d expected=%zu (num_waiters=%zu)\n",
                   S.wokeC.load(), NW, nf.num_waiters());
      // one extra rescue attempt: on a correct implementation this changes
      // nothing, on a broken one it just confirms the thread is stuck
      nf.notify_all();
      if(!wait_for([&]{ return S.wokeC.load(std::memory_order_seq_cst) == (int)NW; },
                   milliseconds(500))) {
        fail("phase C: lost wakeup in the racy prepare/commit window - "
             "a waiter is blocked forever");
      }
      fail("phase C: waiter only woke after an extra notification (lost wakeup)");
    }

    for(auto& t : ths) {
      t.join();
    }

    if(nf.num_waiters() != 0) {
      std::fprintf(stderr, "num_waiters=%zu expected=0\n", nf.num_waiters());
      fail("end of round: notifier still reports registered waiters "
           "although every worker has finished");
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

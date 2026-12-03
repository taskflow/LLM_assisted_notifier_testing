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
// Test idea
//
// The notifier protocol is:
//
//   waiter:                          notifier:
//     if (pred) act();                 pred = true;
//     prepare_wait(w);                 notify_one();
//     if (pred) { cancel_wait(w); }
//     else      { commit_wait(w); }
//
// The dangerous instant is the transition prepare_wait -> commit_wait.  A
// notify landing in that window must never be lost: either the waiter observes
// the predicate (and cancels), or the notifier observes the registered waiter
// and bumps the epoch so that commit_wait returns.  If neither side sees the
// other, the waiter blocks forever.
//
// Phase A: deterministic interleaving.  The notifier is released *exactly*
//          inside the window (after prepare_wait returned, before/while
//          commit_wait is entered).  A correct implementation must always wake
//          the waiter here.
// Phase B: racy interleaving.  Both threads are started together with random
//          micro-jitter so that the predicate store and the waiter
//          registration race; this exercises the store/load ordering
//          (Dekker) requirement of the protocol.
//
// A stuck waiter is detected with a generous timeout and reported via fail().
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

inline void cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

struct Ctx {
  tf::AtomicNotifier* nf {nullptr};

  std::atomic<uint64_t> gen {0};   // iteration ticket published by main
  std::atomic<int>      stop {0};

  std::atomic<int>      phase {0}; // 0 = deterministic window, 1 = race
  std::atomic<int>      mode  {0}; // 0 = notify_one, 1 = notify_all

  std::atomic<int>      pred {0};      // user predicate
  std::atomic<int>      prepared {0};  // waiter finished prepare_wait
  std::atomic<int>      in_commit {0}; // waiter about to call commit_wait
  std::atomic<int>      done_w {0};
  std::atomic<int>      done_n {0};

  std::atomic<unsigned> jw {0}, jn {0}, jw2 {0};
};

// spin until main publishes ticket g; returns false if the test is over
inline bool wait_ticket(Ctx* c, uint64_t g) {
  unsigned spins = 0;
  while(c->gen.load(std::memory_order_acquire) < g) {
    if(c->stop.load(std::memory_order_relaxed)) return false;
    if(++spins > 4096) { std::this_thread::yield(); spins = 0; }
    else               { cpu_pause(); }
  }
  return c->stop.load(std::memory_order_relaxed) == 0;
}

void waiter_fn(Ctx* c) {
  for(uint64_t g = 1; ; ++g) {
    if(!wait_ticket(c, g)) return;

    const int      ph = c->phase.load(std::memory_order_relaxed);
    const unsigned j  = c->jw.load(std::memory_order_relaxed);
    for(unsigned k = 0; k < j; ++k) cpu_pause();

    if(ph == 0) {
      // ---- deterministic: force the notify into the window --------------
      c->nf->prepare_wait(0);
      c->prepared.store(1, std::memory_order_release);   // opens the window
      const unsigned j2 = c->jw2.load(std::memory_order_relaxed);
      for(unsigned k = 0; k < j2; ++k) cpu_pause();
      c->in_commit.store(1, std::memory_order_relaxed);
      c->nf->commit_wait(0);   // must return: a notify happened after prepare
    }
    else {
      // ---- racy: full canonical protocol --------------------------------
      if(c->pred.load(std::memory_order_relaxed) == 0) {
        c->nf->prepare_wait(0);
        if(c->pred.load(std::memory_order_relaxed) != 0) {
          c->nf->cancel_wait(0);
        }
        else {
          c->in_commit.store(1, std::memory_order_relaxed);
          c->nf->commit_wait(0);
        }
      }
    }

    c->done_w.store(1, std::memory_order_release);
  }
}

void notifier_fn(Ctx* c) {
  for(uint64_t g = 1; ; ++g) {
    if(!wait_ticket(c, g)) return;

    const int      ph = c->phase.load(std::memory_order_relaxed);
    const int      md = c->mode.load(std::memory_order_relaxed);
    const unsigned j  = c->jn.load(std::memory_order_relaxed);
    for(unsigned k = 0; k < j; ++k) cpu_pause();

    if(ph == 0) {
      // wait until the waiter is exactly between prepare_wait and commit_wait
      unsigned spins = 0;
      while(c->prepared.load(std::memory_order_acquire) == 0) {
        if(c->stop.load(std::memory_order_relaxed)) return;
        if(++spins > 4096) { std::this_thread::yield(); spins = 0; }
        else               { cpu_pause(); }
      }
    }

    c->pred.store(1, std::memory_order_relaxed);   // predicate becomes true
    if(md == 0) c->nf->notify_one();
    else        c->nf->notify_all();

    c->done_n.store(1, std::memory_order_release);
  }
}

} // namespace

int main() {

  // Heap allocated and intentionally never freed: if we bail out with fail()
  // while a thread is still blocked, nothing it touches gets destroyed.
  Ctx* c  = new Ctx();
  c->nf   = new tf::AtomicNotifier(1);

  std::thread tw(waiter_fn, c);
  std::thread tn(notifier_fn, c);

  const auto T0        = clk::now();
  const auto BUDGET    = std::chrono::milliseconds(18000);
  const auto STUCK_TMO = std::chrono::milliseconds(2000);

  const int  A_ITERS = 400;    // deterministic window iterations per round
  const int  B_ITERS = 3000;   // racy iterations per round

  uint64_t ticket = 0;
  uint64_t rng    = 0x9E3779B97F4A7C15ull;
  bool     out_of_time = false;

  for(int round = 1; round <= 1000000 && !out_of_time; ++round) {

    if(clk::now() - T0 > BUDGET) break;

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(int i = 0; i < A_ITERS + B_ITERS; ++i) {

      if((i & 127) == 0 && clk::now() - T0 > BUDGET) { out_of_time = true; break; }

      const int ph = (i < A_ITERS) ? 0 : 1;

      rng = rng * 6364136223846793005ull + 1442695040888963407ull;
      const unsigned jw  = (unsigned)((rng >> 33) % 96u);
      const unsigned jn  = (unsigned)((rng >> 17) % 96u);
      const unsigned jw2 = (unsigned)((rng >> 50) % 24u);

      c->pred.store(0, std::memory_order_relaxed);
      c->prepared.store(0, std::memory_order_relaxed);
      c->in_commit.store(0, std::memory_order_relaxed);
      c->done_w.store(0, std::memory_order_relaxed);
      c->done_n.store(0, std::memory_order_relaxed);
      c->phase.store(ph, std::memory_order_relaxed);
      c->mode.store(((i & 3) == 3) ? 1 : 0, std::memory_order_relaxed);
      c->jw.store(jw, std::memory_order_relaxed);
      c->jn.store(jn, std::memory_order_relaxed);
      c->jw2.store(jw2, std::memory_order_relaxed);

      ++ticket;
      c->gen.store(ticket, std::memory_order_release);   // start both threads

      // ---- wait for the iteration to finish, with a stuck detector ------
      const auto t1 = clk::now();
      unsigned spins = 0, loops = 0;
      for(;;) {
        if(c->done_w.load(std::memory_order_acquire) &&
           c->done_n.load(std::memory_order_acquire)) {
          break;
        }
        if(++spins < 8192) cpu_pause();
        else               std::this_thread::yield();

        if((++loops & 1023u) == 0 && clk::now() - t1 > STUCK_TMO) {
          const bool dn = c->done_n.load(std::memory_order_acquire) != 0;
          const bool dw = c->done_w.load(std::memory_order_acquire) != 0;
          if(dn && !dw) {
            if(c->in_commit.load(std::memory_order_relaxed)) {
              if(ph == 0) {
                fail("lost wakeup: notify() issued strictly between "
                     "prepare_wait() and commit_wait() did not wake the "
                     "waiter (blocked forever in commit_wait)");
              }
              fail("lost wakeup: predicate was set and notify() issued, yet "
                   "the waiter neither observed the predicate after "
                   "prepare_wait() nor was woken from commit_wait()");
            }
            fail("waiter never completed after the predicate was set and "
                 "notify() returned");
          }
          if(!dn && dw) {
            fail("notifier never completed (stuck notify path)");
          }
          fail("deadlock: neither waiter nor notifier completed the "
               "prepare_wait/commit_wait handshake");
        }
      }

      if(c->pred.load(std::memory_order_acquire) != 1) {
        fail("predicate lost: notifier reported completion without a visible "
             "predicate store");
      }
      if(c->nf->num_waiters() != 0) {
        fail("waiter accounting broken: num_waiters() != 0 after the wait "
             "protocol completed");
      }
    }
  }

  c->stop.store(1, std::memory_order_relaxed);
  ++ticket;
  c->gen.store(ticket, std::memory_order_release);
  tw.join();
  tn.join();

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

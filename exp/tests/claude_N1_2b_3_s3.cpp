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
// This test hammers the two-phase wait protocol of tf::NonblockingNotifier and
// in particular the window between prepare_wait() and commit_wait().
//
// Every trial:
//   * NUM_WAITERS waiter threads run the documented protocol
//         prepare_wait(wid);
//         if(predicate) { cancel_wait(wid); ... }
//         <-- window: the waiter publishes "I am here" and stalls -->
//         commit_wait(wid);
//   * a separate notifier thread waits until *every* waiter has announced that
//     it is inside that window, then sets the predicate and issues exactly
//     NUM_WAITERS wake-ups (notify_all / notify_n / notify_one mixes).
//
// Because the notification is delivered while the waiters are somewhere
// between prepare_wait() and being parked inside commit_wait() (the exact spot
// is randomized by two spin delays), the protocol must guarantee that no
// wake-up is lost: every waiter has to leave commit_wait().  Any waiter that
// stays parked shows up as a trial timeout, which is reported through fail().
//
// A correct implementation never loses a wake-up here, so this test passes
// against the unmodified notifier.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

constexpr int    NUM_WAITERS      = 3;
constexpr size_t NOTIFIER_SIZE    = 4;     // > NUM_WAITERS so notify_n takes the n-path
constexpr int    TRIALS_PER_ROUND = 48;
constexpr int    MAX_ROUNDS       = 20000;
constexpr auto   TIME_BUDGET      = std::chrono::milliseconds(13000);
constexpr auto   TRIAL_TIMEOUT    = std::chrono::milliseconds(5000);

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

struct Spinner {
  int n = 0;
  void operator()() {
    if(++n < 128) { cpu_relax(); }
    else { n = 0; std::this_thread::yield(); }
  }
};

struct Shared {
  tf::NonblockingNotifier notifier{NOTIFIER_SIZE};

  std::atomic<uint64_t> trial{0};          // published by the coordinator
  std::atomic<int>      predicate{0};      // the user-level wait predicate
  std::atomic<int>      in_window[NUM_WAITERS];
  std::atomic<int>      waiters_done{0};
  std::atomic<int>      notifier_done{0};
  std::atomic<unsigned> wdelay{0};
  std::atomic<unsigned> ndelay{0};
  std::atomic<unsigned> variant{0};
  std::atomic<bool>     stop{false};
  std::atomic<bool>     window_timeout{false};

  // coverage statistics
  std::atomic<uint64_t> hit_committed{0};  // waiters already parked at notify time
  std::atomic<uint64_t> hit_prewait{0};    // waiters still in the prewait window

  Shared() {
    for(int i = 0; i < NUM_WAITERS; ++i) in_window[i].store(0);
  }
};

void waiter_main(Shared* S, int wid) {
  uint64_t seen = 0;
  Spinner sp;
  for(;;) {
    uint64_t t;
    while((t = S->trial.load(std::memory_order_acquire)) == seen) {
      if(S->stop.load(std::memory_order_acquire)) return;
      sp();
    }
    seen = t;

    const unsigned dw = S->wdelay.load(std::memory_order_relaxed) + 7u * unsigned(wid);

    for(;;) {
      if(S->predicate.load(std::memory_order_seq_cst) != 0) break;

      S->notifier.prepare_wait(size_t(wid));

      if(S->predicate.load(std::memory_order_seq_cst) != 0) {
        S->notifier.cancel_wait(size_t(wid));
        break;
      }

      // ---- we are now inside the prepare_wait -> commit_wait window ----
      S->in_window[wid].store(1, std::memory_order_seq_cst);
      for(unsigned k = 0; k < dw; ++k) cpu_relax();

      S->notifier.commit_wait(size_t(wid));   // must not swallow the notification

      // Give the (already performed) predicate store a chance to become
      // visible before deciding to wait once more; this keeps the test from
      // re-parking on a stale read, which would be our bug, not the notifier's.
      for(int k = 0; k < 50000 && S->predicate.load(std::memory_order_seq_cst) == 0; ++k) {
        cpu_relax();
      }
    }

    S->waiters_done.fetch_add(1, std::memory_order_release);
  }
}

void notifier_main(Shared* S) {
  uint64_t seen = 0;
  Spinner sp;
  for(;;) {
    uint64_t t;
    while((t = S->trial.load(std::memory_order_acquire)) == seen) {
      if(S->stop.load(std::memory_order_acquire)) return;
      sp();
    }
    seen = t;

    // wait until every waiter is inside the prepare_wait/commit_wait window
    const auto dl = clk::now() + TRIAL_TIMEOUT;
    bool ok = true;
    for(int i = 0; i < NUM_WAITERS && ok; ++i) {
      int spins = 0;
      while(S->in_window[i].load(std::memory_order_acquire) == 0) {
        if(((++spins) & 1023) == 0 && clk::now() > dl) { ok = false; break; }
        sp();
      }
    }
    if(!ok) {
      S->window_timeout.store(true, std::memory_order_release);
      S->notifier_done.store(1, std::memory_order_release);
      continue;
    }

    // land the notification somewhere inside the window (before the waiters
    // park, while they park, or after they parked)
    const unsigned nd = S->ndelay.load(std::memory_order_relaxed);
    for(unsigned k = 0; k < nd; ++k) cpu_relax();

    size_t committed = S->notifier.num_waiters();
    if(committed > size_t(NUM_WAITERS)) committed = size_t(NUM_WAITERS);
    S->hit_committed.fetch_add(committed, std::memory_order_relaxed);
    S->hit_prewait.fetch_add(size_t(NUM_WAITERS) - committed, std::memory_order_relaxed);

    // publish the predicate first, then notify (as required by the protocol)
    S->predicate.store(1, std::memory_order_seq_cst);

    switch(S->variant.load(std::memory_order_relaxed) & 3u) {
      case 0:
        S->notifier.notify_all();
        break;
      case 1:
        S->notifier.notify_n(NUM_WAITERS);
        break;
      case 2:
        for(int i = 0; i < NUM_WAITERS; ++i) S->notifier.notify_one();
        break;
      default:
        S->notifier.notify_one();
        S->notifier.notify_n(NUM_WAITERS - 1);
        break;
    }

    S->notifier_done.store(1, std::memory_order_release);
  }
}

} // namespace

int main() {

  // heap allocated: fail()/exit() must not run the notifier destructor with
  // threads still running.
  Shared* S = new Shared();

  std::vector<std::thread> th;
  for(int i = 0; i < NUM_WAITERS; ++i) th.emplace_back(waiter_main, S, i);
  th.emplace_back(notifier_main, S);

  const auto start = clk::now();
  uint64_t seq = 0;
  uint32_t rng = 0x9e3779b9u;
  int round = 0;

  for(round = 1; round <= MAX_ROUNDS; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    for(int trial = 0; trial < TRIALS_PER_ROUND; ++trial) {

      rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;

      S->predicate.store(0, std::memory_order_relaxed);
      for(int i = 0; i < NUM_WAITERS; ++i) {
        S->in_window[i].store(0, std::memory_order_relaxed);
      }
      S->waiters_done.store(0, std::memory_order_relaxed);
      S->notifier_done.store(0, std::memory_order_relaxed);
      S->window_timeout.store(false, std::memory_order_relaxed);
      S->wdelay.store(rng % 64u, std::memory_order_relaxed);
      S->ndelay.store((rng >> 9) % 128u, std::memory_order_relaxed);
      S->variant.store(unsigned(trial), std::memory_order_relaxed);

      S->trial.store(++seq, std::memory_order_release);   // start the trial

      const auto dl = clk::now() + TRIAL_TIMEOUT;
      int spins = 0;
      for(;;) {
        const int wd  = S->waiters_done.load(std::memory_order_acquire);
        const int nd2 = S->notifier_done.load(std::memory_order_acquire);
        if(wd == NUM_WAITERS && nd2 == 1) break;

        if(((++spins) & 255) == 0 && clk::now() > dl) {
          if(S->window_timeout.load(std::memory_order_acquire)) {
            fail("waiters never reached the prepare_wait/commit_wait window "
                 "(waiter stuck before commit_wait)");
          }
          if(nd2 == 1) {
            fail("lost wake-up: a notification issued between prepare_wait and "
                 "commit_wait did not release all waiters (waiter still parked)");
          }
          fail("deadlock around the prepare_wait -> commit_wait transition");
        }
        if((spins & 63) == 0) std::this_thread::yield(); else cpu_relax();
      }

      if(S->window_timeout.load(std::memory_order_relaxed)) {
        fail("waiters never reached the prepare_wait/commit_wait window "
             "(waiter stuck before commit_wait)");
      }
      if(S->predicate.load(std::memory_order_relaxed) != 1) {
        fail("predicate was not published although the notifier finished");
      }
      if(S->notifier.num_waiters() != 0) {
        fail("a waiter is still registered as parked after every waiter "
             "returned from commit_wait");
      }
    }

    if(clk::now() - start > TIME_BUDGET) break;
  }

  S->stop.store(true, std::memory_order_release);
  for(auto& t : th) t.join();

  std::fprintf(stderr,
    "no bug found; rounds=%d trials=%llu window-hits(prewait)=%llu "
    "window-hits(committed)=%llu\n",
    round, (unsigned long long)seq,
    (unsigned long long)S->hit_prewait.load(),
    (unsigned long long)S->hit_committed.load());

  // the notifier destructor asserts that no prewaiter/waiter leaked
  delete S;

  return 0;
}

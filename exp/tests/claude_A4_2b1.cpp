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
// Structure of one round:
//   * every worker calls prepare_wait(i), checks the (still false) predicate
//     and then calls commit_wait(i)  -> "committed waiter" state
//   * the main thread waits until *all* workers have registered
//     (prepare_wait done, predicate observed false) before touching the
//     predicate or the notifier -> requirement (1)
//   * the main thread sets the predicate and issues exactly one notification
//     of a given flavour, then waits for the wakeups with a hard deadline
//     -> requirement (2)
//   * the number of threads that actually returned from commit_wait is
//     compared with the expected number -> requirement (3)
//
// In addition the waiter bookkeeping invariants that the notifier itself
// asserts on ( (state & WAITER_MASK) == 0 when nobody is waiting ) are checked
// after every round, and num_waiters() is checked while all workers are known
// to be committed waiters.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>

using namespace std::chrono;

namespace {

constexpr int    WATCHDOG_MS = 9000;   // no progress at all -> deadlock
constexpr int    PREPARE_MS  = 4000;   // deadline for reaching committed state
constexpr int    WAKE_MS     = 2500;   // deadline for wakeups
constexpr int    BUDGET_MS   = 10000;  // total time spent running rounds
constexpr int    MAX_ROUNDS  = 1500;

std::atomic<uint64_t> g_heartbeat{0};
std::atomic<bool>     g_finished{false};

size_t NT = 4;   // number of worker threads == number of waiter slots

struct Shared {
  tf::AtomicNotifier*   nf{nullptr};
  std::atomic<uint64_t> go{0};          // round number the workers may enter
  std::atomic<int>      predicate{0};   // user predicate
  std::atomic<size_t>   prepared{0};    // workers that committed to waiting
  std::atomic<size_t>   woken{0};       // workers that returned from commit_wait
  std::atomic<size_t>   cancelled{0};   // workers that cancelled their wait
  std::atomic<size_t>   done{0};        // workers that finished the round
  std::atomic<bool>     stop{false};
};

template <typename P>
bool wait_for_pred(P pred, int ms) {
  const auto deadline = steady_clock::now() + milliseconds(ms);
  while(!pred()) {
    if(steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(microseconds(100));
  }
  return true;
}

void watchdog() {
  uint64_t last = g_heartbeat.load(std::memory_order_relaxed);
  auto last_t   = steady_clock::now();
  while(!g_finished.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(milliseconds(50));
    const uint64_t h = g_heartbeat.load(std::memory_order_relaxed);
    if(h != last) {
      last   = h;
      last_t = steady_clock::now();
    }
    else if(duration_cast<milliseconds>(steady_clock::now() - last_t).count()
            > WATCHDOG_MS) {
      fail("watchdog timeout: the test made no progress for 9s "
           "(deadlock / lost wakeup: a thread is stuck in commit_wait)");
    }
  }
}

void worker(size_t id, Shared* s) {
  uint64_t r = 0;
  for(;;) {
    ++r;
    int spins = 0;
    while(s->go.load(std::memory_order_acquire) < r) {
      if(s->stop.load(std::memory_order_acquire)) {
        return;
      }
      if(++spins < 512) {
        std::this_thread::yield();
      }
      else {
        std::this_thread::sleep_for(microseconds(50));
      }
    }
    if(s->stop.load(std::memory_order_acquire)) {
      return;
    }

    // ---- canonical waiting protocol -------------------------------------
    s->nf->prepare_wait(id);
    if(s->predicate.load(std::memory_order_seq_cst) != 0) {
      s->nf->cancel_wait(id);
      s->cancelled.fetch_add(1, std::memory_order_release);
    }
    else {
      // From here on this thread is a *committed* waiter: the main thread is
      // only allowed to notify after having seen this counter.
      s->prepared.fetch_add(1, std::memory_order_release);
      s->nf->commit_wait(id);
      s->woken.fetch_add(1, std::memory_order_release);
    }
    // --------------------------------------------------------------------

    s->done.fetch_add(1, std::memory_order_release);
  }
}

} // namespace

int main() {

  const unsigned hc = std::thread::hardware_concurrency();
  NT = hc ? std::min<unsigned>(8u, std::max<unsigned>(4u, hc)) : 4u;

  // Heap allocated on purpose: on the failure path we call std::exit() while
  // worker threads may still be blocked, and we must not run ~AtomicNotifier
  // (its own assertion would replace our DETECTED message with an abort).
  tf::AtomicNotifier* nf = new tf::AtomicNotifier(NT);
  Shared* s = new Shared();
  s->nf = nf;

  std::vector<std::thread> ths;
  ths.reserve(NT);
  for(size_t i = 0; i < NT; ++i) {
    ths.emplace_back(worker, i, s);
  }
  std::thread wd(watchdog);

  const size_t settle_us[4] = {0, 50, 250, 1500};

  const auto start = steady_clock::now();
  int round = 0;

  while(round < MAX_ROUNDS &&
        duration_cast<milliseconds>(steady_clock::now() - start).count() < BUDGET_MS) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    if(nf->num_waiters() != 0) {
      fail("stale waiter count at the beginning of a round: a previous "
           "commit_wait/cancel_wait leaked its waiter registration");
    }

    s->predicate.store(0, std::memory_order_relaxed);
    s->prepared.store(0, std::memory_order_relaxed);
    s->woken.store(0, std::memory_order_relaxed);
    s->cancelled.store(0, std::memory_order_relaxed);
    s->done.store(0, std::memory_order_relaxed);

    const int kind = round % 5;

    // release the workers into this round
    s->go.store(static_cast<uint64_t>(round), std::memory_order_release);

    if(kind == 4) {
      // -------- racy round: notify concurrently with prepare_wait ---------
      // Dekker's protocol guarantees that a *single* notify_all() issued after
      // the predicate store releases every waiter (either it sees the
      // predicate and cancels, or it is woken).
      s->predicate.store(1, std::memory_order_seq_cst);
      nf->notify_all();
      if(!wait_for_pred([&]{ return s->done.load(std::memory_order_acquire) == NT; },
                        WAKE_MS)) {
        fail("racy round: one notify_all() issued after setting the predicate "
             "did not release all waiters (lost wakeup)");
      }
    }
    else {
      // -------- force every worker into the committed waiter state --------
      if(!wait_for_pred([&]{ return s->prepared.load(std::memory_order_acquire) == NT; },
                        PREPARE_MS)) {
        fail("workers did not reach the committed-waiter state within 4s");
      }

      const size_t us = settle_us[round % 4];
      if(us) {
        std::this_thread::sleep_for(microseconds(us));
      }
      else {
        std::this_thread::yield();
      }

      // No notification has been issued yet, so commit_wait must not have
      // returned for anybody (the epoch cannot have changed).
      if(s->woken.load(std::memory_order_acquire) != 0) {
        fail("commit_wait() returned before any notification was issued "
             "(the epoch check is broken)");
      }
      // Every worker did exactly one prepare_wait and none of them returned.
      if(nf->num_waiters() != NT) {
        fail("num_waiters() does not match the number of committed waiters");
      }

      s->predicate.store(1, std::memory_order_seq_cst);

      if(kind == 0) {
        nf->notify_all();
        if(!wait_for_pred([&]{ return s->woken.load(std::memory_order_acquire) == NT; },
                          WAKE_MS)) {
          fail("notify_all() did not wake all committed waiters (lost wakeup)");
        }
      }
      else if(kind == 1) {
        nf->notify_n(NT);
        if(!wait_for_pred([&]{ return s->woken.load(std::memory_order_acquire) == NT; },
                          WAKE_MS)) {
          fail("notify_n(N) did not wake all N committed waiters (lost wakeup)");
        }
      }
      else if(kind == 2) {
        nf->notify_one();
        if(!wait_for_pred([&]{ return s->woken.load(std::memory_order_acquire) >= 1; },
                          WAKE_MS)) {
          fail("notify_one() did not wake any committed waiter (lost wakeup)");
        }
        if(s->done.load(std::memory_order_acquire) != NT) {
          nf->notify_all();
          if(!wait_for_pred([&]{ return s->woken.load(std::memory_order_acquire) == NT; },
                            WAKE_MS)) {
            fail("notify_all() after notify_one() did not wake the remaining "
                 "committed waiters (lost wakeup)");
          }
        }
      }
      else { // kind == 3
        const size_t k = NT / 2;   // 1 <= k < NT
        nf->notify_n(k);
        if(!wait_for_pred([&]{ return s->woken.load(std::memory_order_acquire) >= k; },
                          WAKE_MS)) {
          fail("notify_n(k) woke fewer than k committed waiters (lost wakeup)");
        }
        if(s->done.load(std::memory_order_acquire) != NT) {
          nf->notify_all();
          if(!wait_for_pred([&]{ return s->woken.load(std::memory_order_acquire) == NT; },
                            WAKE_MS)) {
            fail("notify_all() did not wake the remaining committed waiters "
                 "(lost wakeup)");
          }
        }
      }

      // exact accounting: all NT threads were committed waiters, so exactly
      // NT of them must have been woken and none of them may have cancelled.
      if(s->cancelled.load(std::memory_order_acquire) != 0) {
        fail("a worker cancelled its wait although it had already committed");
      }
      if(s->woken.load(std::memory_order_acquire) != NT) {
        fail("wrong number of woken threads: expected exactly N wakeups");
      }
    }

    if(!wait_for_pred([&]{ return s->done.load(std::memory_order_acquire) == NT; },
                      WAKE_MS)) {
      fail("not every worker finished the round (a thread is still blocked: "
           "lost wakeup)");
    }

    if(s->woken.load(std::memory_order_acquire) +
       s->cancelled.load(std::memory_order_acquire) != NT) {
      fail("bookkeeping mismatch: woken + cancelled != number of workers");
    }

    // Every waiter returned from commit_wait()/cancel_wait(), hence the
    // notifier's waiter count must be back to zero (this is exactly the
    // invariant ~AtomicNotifier() asserts).
    if(nf->num_waiters() != 0) {
      fail("waiter count not restored to zero after every waiter returned "
           "(commit_wait/cancel_wait leaked a waiter registration)");
    }

    g_heartbeat.fetch_add(1, std::memory_order_relaxed);
  }

  // ---- shutdown -----------------------------------------------------------
  s->stop.store(true, std::memory_order_release);
  for(auto& t : ths) {
    t.join();          // if a worker is stuck, the watchdog fires
  }
  g_finished.store(true, std::memory_order_release);
  wd.join();

  if(nf->num_waiters() != 0) {
    fail("waiter count not zero after all workers exited");
  }

  delete nf;           // destructor assertion must hold on the clean path
  delete s;

  std::fprintf(stderr, "completed %d rounds with %zu threads: no bug found\n",
               round, NT);
  return 0;
}

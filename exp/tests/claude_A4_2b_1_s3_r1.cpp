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
// This test checks BOTH properties of tf::AtomicNotifier:
//
//   (A) liveness  - a committed waiter must be woken by notify_*()        and
//   (B) accounting- the internal waiter count must be exact:
//                     * == k while exactly k threads are parked
//                     * == 0 once every thread has left prepare/commit/cancel
//
// (B) is what the previous test missed: it never queried num_waiters() and it
// leaked the notifier so that even the class' own destructor assertion
// (_state & WAITER_MASK) == 0 could not fire.  An implementation whose
// commit_wait() forgets to release its waiter slot still wakes everybody, so a
// pure liveness test can never see it.
// ---------------------------------------------------------------------------

using clock_type = std::chrono::steady_clock;

static tf::AtomicNotifier* g_nf = nullptr;
static unsigned            g_N  = 0;

static std::atomic<unsigned> g_go{0};         // round token
static std::atomic<bool>     g_stop{false};
static std::atomic<unsigned> g_committing{0}; // threads that announced prepare_wait
static std::atomic<unsigned> g_woken{0};      // threads that finished the round
static std::atomic<int>      g_mode{0};
static std::atomic<bool>     g_pred{false};   // user predicate (mode 2)
static std::atomic<bool>     g_release{false};// lets mode-3 threads cancel

template <typename F>
static bool spin_until(F pred, unsigned timeout_ms) {
  auto deadline = clock_type::now() + std::chrono::milliseconds(timeout_ms);
  unsigned n = 0;
  while(!pred()) {
    if(++n < 2048) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    if(clock_type::now() >= deadline) {
      return pred();
    }
  }
  return true;
}

// Wait (with a generous tolerance) until the notifier reports `expect` waiters.
// A correct implementation reaches the value immediately at the synchronisation
// points where this is called; the tolerance only guards against scheduling
// hiccups and never lets a leaking implementation pass.
static bool waiters_settle_to(size_t expect, unsigned timeout_ms) {
  return spin_until([expect]{ return g_nf->num_waiters() == expect; }, timeout_ms);
}

static void report_waiters(size_t expect, unsigned round, const char* where) {
  std::fprintf(stderr,
    "round %u (%s): num_waiters()=%zu expected=%zu size()=%zu\n",
    round, where, g_nf->num_waiters(), expect, g_nf->size());
}

static void worker(unsigned id) {

  unsigned my_round = 0;

  for(;;) {

    while(g_go.load(std::memory_order_acquire) == my_round) {
      if(g_stop.load(std::memory_order_acquire)) {
        return;
      }
      std::this_thread::yield();
    }
    my_round = g_go.load(std::memory_order_acquire);

    if(g_stop.load(std::memory_order_acquire)) {
      return;
    }

    const int mode = g_mode.load(std::memory_order_relaxed);

    if(mode == 2) {
      // full protocol with a user predicate, racing against the notifier
      if(g_pred.load(std::memory_order_acquire)) {
        g_woken.fetch_add(1, std::memory_order_release);
        continue;
      }
      g_nf->prepare_wait(id);
      if(g_pred.load(std::memory_order_acquire)) {
        g_nf->cancel_wait(id);
        g_woken.fetch_add(1, std::memory_order_release);
        continue;
      }
      g_committing.fetch_add(1, std::memory_order_release);
      g_nf->commit_wait(id);
      g_woken.fetch_add(1, std::memory_order_release);
    }
    else if(mode == 3) {
      // prepare_wait + cancel_wait only: nobody ever parks
      g_nf->prepare_wait(id);
      g_committing.fetch_add(1, std::memory_order_release);
      while(!g_release.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      g_nf->cancel_wait(id);
      g_woken.fetch_add(1, std::memory_order_release);
    }
    else {
      // unconditional commit: everybody is guaranteed to park
      g_nf->prepare_wait(id);
      g_committing.fetch_add(1, std::memory_order_release);
      g_nf->commit_wait(id);
      g_woken.fetch_add(1, std::memory_order_release);
    }
  }
}

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc < 4) hc = 4;
  if(hc > 8) hc = 8;
  g_N = hc;

  g_nf = new tf::AtomicNotifier(g_N);

  if(g_nf->size() != g_N) {
    fail("size() does not match the number of waiter slots requested");
  }
  if(g_nf->num_waiters() != 0) {
    fail("a freshly constructed notifier reports a non-zero waiter count");
  }

  // notify on an empty notifier must be a no-op w.r.t. the waiter count
  g_nf->notify_one();
  g_nf->notify_all();
  g_nf->notify_n(g_N);
  if(g_nf->num_waiters() != 0) {
    fail("notifying an idle notifier changed the waiter count");
  }

  std::vector<std::thread> threads;
  threads.reserve(g_N);
  for(unsigned i=0; i<g_N; ++i) {
    threads.emplace_back(worker, i);
  }

  const unsigned MAX_ROUNDS = 4000;
  const auto     t0         = clock_type::now();
  unsigned       round      = 0;

  for(; round < MAX_ROUNDS; ++round) {

    if(clock_type::now() - t0 > std::chrono::seconds(12)) {
      break;   // keep the total runtime well below the harness limit
    }

    std::fprintf(stderr, "ROUND %u\n", round);

    const int mode = static_cast<int>(round % 4);

    g_committing.store(0, std::memory_order_relaxed);
    g_woken.store(0, std::memory_order_relaxed);
    g_pred.store(false, std::memory_order_relaxed);
    g_release.store(false, std::memory_order_relaxed);
    g_mode.store(mode, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);

    // invariant at the start of a quiescent round
    if(g_nf->num_waiters() != 0) {
      report_waiters(0, round, "quiescent, before round");
      fail("stale waiters: the notifier still reports registered waiters although "
           "every thread already returned from commit_wait()/cancel_wait()");
    }

    g_go.fetch_add(1, std::memory_order_release);   // release the workers

    if(mode == 0 || mode == 1) {

      // (1) force every thread into the committed waiter state
      if(!spin_until([]{ return g_committing.load(std::memory_order_acquire) == g_N; },
                     4000)) {
        std::fprintf(stderr, "committing=%u expected=%u\n",
                     g_committing.load(), g_N);
        fail("threads failed to reach the committed-wait state (deadlock before notify)");
      }

      std::this_thread::sleep_for(
        std::chrono::microseconds((round % 8 == 0) ? 2000 : 200)
      );

      if(g_woken.load(std::memory_order_acquire) != 0) {
        fail("a thread returned from commit_wait before any notification was issued");
      }

      // (B) exactly g_N waiters must be registered right now
      if(!waiters_settle_to(g_N, 500)) {
        report_waiters(g_N, round, "all threads parked");
        fail("wrong waiter accounting while all threads are parked "
             "(count does not match the number of committed waiters)");
      }

      if(mode == 0) {
        g_nf->notify_all();
        if(!spin_until([]{ return g_woken.load(std::memory_order_acquire) == g_N; },
                       3000)) {
          std::fprintf(stderr, "woken=%u expected=%u\n", g_woken.load(), g_N);
          fail("lost wakeup: notify_all() did not wake all committed waiters");
        }
      }
      else {
        unsigned k = g_N / 2;
        if(k == 0) k = 1;
        g_nf->notify_n(k);
        if(!spin_until([k]{ return g_woken.load(std::memory_order_acquire) >= k; },
                       3000)) {
          std::fprintf(stderr, "woken=%u expected>=%u\n", g_woken.load(), k);
          fail("lost wakeup: notify_n() woke fewer waiters than requested");
        }
        g_nf->notify_all();
        if(!spin_until([]{ return g_woken.load(std::memory_order_acquire) == g_N; },
                       3000)) {
          std::fprintf(stderr, "woken=%u expected=%u\n", g_woken.load(), g_N);
          fail("lost wakeup: notify_all() after notify_n() left waiters blocked");
        }
      }
    }
    else if(mode == 3) {

      if(!spin_until([]{ return g_committing.load(std::memory_order_acquire) == g_N; },
                     4000)) {
        std::fprintf(stderr, "committing=%u expected=%u\n",
                     g_committing.load(), g_N);
        fail("threads failed to complete prepare_wait()");
      }

      if(!waiters_settle_to(g_N, 500)) {
        report_waiters(g_N, round, "all threads in prepare_wait");
        fail("wrong waiter accounting after prepare_wait()");
      }

      g_release.store(true, std::memory_order_release);

      if(!spin_until([]{ return g_woken.load(std::memory_order_acquire) == g_N; },
                     3000)) {
        fail("threads failed to complete cancel_wait()");
      }
    }
    else {
      // racy handshake: predicate is published while the workers are somewhere
      // between prepare_wait() and commit_wait()
      unsigned spin = (round * 2654435761u) % 30000u;
      for(volatile unsigned s=0; s<spin; ++s) { /* burn a little time */ }

      g_pred.store(true, std::memory_order_release);
      g_nf->notify_all();

      if(!spin_until([]{ return g_woken.load(std::memory_order_acquire) == g_N; },
                     3000)) {
        std::fprintf(stderr, "woken=%u expected=%u committing=%u\n",
                     g_woken.load(), g_N, g_committing.load());
        fail("lost wakeup: waiter stayed blocked although the predicate was set and "
             "notify_all() was called");
      }
    }

    if(g_woken.load(std::memory_order_acquire) > g_N) {
      fail("more wakeups were observed than there are waiters");
    }

    // (B) every thread has left the wait protocol -> no waiter may remain
    if(!waiters_settle_to(0, 1000)) {
      report_waiters(0, round, "all threads done");
      fail("leaked waiter slot: num_waiters() is non-zero although every thread "
           "already returned from commit_wait()/cancel_wait()");
    }

    if(g_nf->num_waiters() > g_nf->size()) {
      report_waiters(0, round, "overflow check");
      fail("waiter count exceeds the number of waiter slots");
    }
  }

  g_stop.store(true, std::memory_order_release);
  g_go.fetch_add(1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  // final quiescent invariant - checked explicitly before destruction so that
  // the reason is reported by fail() rather than by an abort()
  if(g_nf->num_waiters() != 0) {
    report_waiters(0, round, "after join");
    fail("notifier is left with registered waiters after all threads terminated "
         "(destroying it would trip its own internal assertion)");
  }

  delete g_nf;   // must be destructible without tripping the internal assert
  g_nf = nullptr;

  std::fprintf(stderr, "completed %u rounds with %u threads, no bug detected\n",
               round, g_N);
  return 0;
}

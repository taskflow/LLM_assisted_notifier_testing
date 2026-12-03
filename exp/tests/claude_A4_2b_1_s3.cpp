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
// Every round drives all worker threads through the documented protocol:
//
//   prepare_wait(i);            [ optionally check a predicate / cancel_wait ]
//   commit_wait(i);             <-- committed waiter state, blocks on the futex
//
// The main thread only notifies once *all* workers have announced that they are
// about to block (and after a short grace period so that they really are parked
// inside commit_wait).  A notifier that drops a wakeup makes the workers stay
// blocked forever, which is caught by the per-round timeouts below.
//
// Three round flavours are used:
//   mode 0: all N threads committed -> notify_all()   -> exactly N must wake
//   mode 1: all N threads committed -> notify_n(k)    -> at least k must wake,
//                                      then notify_all() -> exactly N total
//   mode 2: racy Dekker handshake (predicate + notify concurrent with
//           prepare_wait/commit_wait) -> exactly N must finish
// ---------------------------------------------------------------------------

using clock_type = std::chrono::steady_clock;

static tf::AtomicNotifier* g_nf = nullptr;   // intentionally leaked (see main)
static unsigned            g_N  = 0;

static std::atomic<unsigned> g_go{0};        // round token
static std::atomic<bool>     g_stop{false};
static std::atomic<unsigned> g_committing{0};// threads about to call commit_wait
static std::atomic<unsigned> g_woken{0};     // threads that finished the round
static std::atomic<int>      g_mode{0};
static std::atomic<bool>     g_pred{false};  // user predicate (mode 2)

template <typename F>
static bool spin_until(F pred, unsigned timeout_ms) {
  auto deadline = clock_type::now() + std::chrono::milliseconds(timeout_ms);
  unsigned n = 0;
  while(!pred()) {
    if(++n < 4096) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    if(clock_type::now() >= deadline) {
      return pred();
    }
  }
  return true;
}

static void worker(unsigned id) {

  unsigned my_round = 0;

  for(;;) {

    // wait for the beginning of the next round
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

  // Leaked on purpose: we never want the notifier's own destructor assertion to
  // interfere with (or substitute for) the checks performed by this test.
  g_nf = new tf::AtomicNotifier(g_N);

  std::vector<std::thread> threads;
  threads.reserve(g_N);
  for(unsigned i=0; i<g_N; ++i) {
    threads.emplace_back(worker, i);
  }

  const unsigned MAX_ROUNDS = 3000;
  const auto     t0         = clock_type::now();
  unsigned       round      = 0;

  for(; round < MAX_ROUNDS; ++round) {

    if(clock_type::now() - t0 > std::chrono::seconds(15)) {
      break;   // keep the total runtime well below the harness limit
    }

    std::fprintf(stderr, "ROUND %u\n", round);

    const int mode = static_cast<int>(round % 3);

    g_committing.store(0, std::memory_order_relaxed);
    g_woken.store(0, std::memory_order_relaxed);
    g_pred.store(false, std::memory_order_relaxed);
    g_mode.store(mode, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);

    g_go.fetch_add(1, std::memory_order_release);   // release the workers

    if(mode == 0 || mode == 1) {

      // (1) force every thread into the committed waiter state
      if(!spin_until([]{ return g_committing.load(std::memory_order_acquire) == g_N; },
                     5000)) {
        std::fprintf(stderr, "committing=%u expected=%u\n",
                     g_committing.load(), g_N);
        fail("threads failed to reach the committed-wait state (deadlock before notify)");
      }

      // give them time to actually park inside commit_wait
      std::this_thread::sleep_for(
        std::chrono::microseconds((round % 8 == 0) ? 3000 : 300)
      );

      if(g_woken.load(std::memory_order_acquire) != 0) {
        fail("a thread returned from commit_wait before any notification was issued");
      }

      if(mode == 0) {
        g_nf->notify_all();
        // (2)+(3) timeout-based deadlock detection, exact wake count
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
        fail("lost wakeup: waiter stayed blocked although the predicate was set and notify_all() was called");
      }
    }

    if(g_woken.load(std::memory_order_acquire) > g_N) {
      fail("more wakeups were observed than there are waiters");
    }
  }

  g_stop.store(true, std::memory_order_release);
  g_go.fetch_add(1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "completed %u rounds with %u threads, no bug detected\n",
               round, g_N);
  return 0;
}

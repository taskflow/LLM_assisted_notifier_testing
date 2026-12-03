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
// Every round has two phases:
//
//  Phase A (deterministic, "committed waiter" phase):
//    - P of the N worker threads run prepare_wait() and then commit_wait().
//    - The main thread waits until all P threads have published that they
//      entered prepare_wait(), then sleeps a little so that they are really
//      parked inside commit_wait(), then verifies that *nobody* has returned
//      from commit_wait() yet (no wake without a notification), then calls
//      notify_all().
//    - Exactly P threads must return from commit_wait(); this is checked with
//      a bounded timeout so that a lost wakeup shows up as a detected bug
//      instead of an infinite hang.
//    - After all P wakeups, the internal waiter count must be back to zero.
//
//  Phase B (racy, the canonical predicate protocol from the class docs):
//    - The main thread sets a predicate and notifies without waiting for the
//      workers, so the Dekker-style handshake between prepare_wait() and
//      notify() is exercised.  A correct implementation can never deadlock
//      here; a lost wakeup shows up as a timeout.
//
// Nothing here relies on implementation details beyond the documented API and
// num_waiters(), so the test passes on a correct implementation.
// ---------------------------------------------------------------------------

using namespace std::chrono;

static size_t                 g_nthreads = 0;
static tf::AtomicNotifier*    g_nt       = nullptr;   // intentionally leaked

static std::atomic<int>    g_startA{0};       // round number for phase A
static std::atomic<int>    g_startB{0};       // round number for phase B
static std::atomic<size_t> g_arrived{0};      // threads that did prepare_wait (A)
static std::atomic<size_t> g_woken{0};        // threads that left commit_wait (A)
static std::atomic<size_t> g_doneB{0};        // threads that finished phase B
static std::atomic<int>    g_pred{0};         // user predicate for phase B
static std::atomic<size_t> g_participants{0}; // P for the current round
static std::atomic<bool>   g_stop{false};

template <typename F>
static bool wait_until(F&& done, int timeout_ms) {
  auto deadline = steady_clock::now() + milliseconds(timeout_ms);
  while(!done()) {
    if(steady_clock::now() > deadline) {
      return false;
    }
    std::this_thread::sleep_for(microseconds(200));
  }
  return true;
}

static void spin_for_round(std::atomic<int>& flag, int r, bool& stopped) {
  size_t spins = 0;
  while(flag.load(std::memory_order_acquire) < r) {
    if(g_stop.load(std::memory_order_acquire)) {
      stopped = true;
      return;
    }
    if((++spins & 1023) == 0) {
      std::this_thread::sleep_for(microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
  stopped = false;
}

static void worker(size_t id) {

  for(int r = 1; ; ++r) {

    bool stopped = false;

    // ---------------- phase A ----------------
    spin_for_round(g_startA, r, stopped);
    if(stopped) return;

    size_t P = g_participants.load(std::memory_order_acquire);

    if(id < P) {
      g_nt->prepare_wait(id);
      g_arrived.fetch_add(1, std::memory_order_release);
      g_nt->commit_wait(id);                              // must block until notify
      g_woken.fetch_add(1, std::memory_order_release);
    }

    // ---------------- phase B ----------------
    spin_for_round(g_startB, r, stopped);
    if(stopped) return;

    if(g_pred.load(std::memory_order_acquire) == 0) {
      g_nt->prepare_wait(id);
      if(g_pred.load(std::memory_order_acquire) != 0) {
        g_nt->cancel_wait(id);
      }
      else {
        g_nt->commit_wait(id);
      }
    }
    g_doneB.fetch_add(1, std::memory_order_release);
  }
}

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  g_nthreads = hc < 4 ? 4 : (hc > 8 ? 8 : hc);

  g_nt = new tf::AtomicNotifier(g_nthreads);   // leaked on purpose

  std::vector<std::thread> threads;
  threads.reserve(g_nthreads);
  for(size_t i = 0; i < g_nthreads; ++i) {
    threads.emplace_back(worker, i);
  }

  const auto t0        = steady_clock::now();
  const auto time_cap  = seconds(15);
  const int  per_wait  = 3000;   // ms, bounded so we never hang
  const int  max_round = 200000;

  int r = 1;
  for(; r <= max_round; ++r) {

    if(steady_clock::now() - t0 > time_cap) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    // number of threads that will actually wait in this round
    size_t P = g_nthreads;
    if(r % 3 == 0) {
      P = g_nthreads / 2;
      if(P == 0) P = 1;
    }

    g_participants.store(P, std::memory_order_relaxed);
    g_arrived.store(0, std::memory_order_relaxed);
    g_woken.store(0, std::memory_order_relaxed);
    g_doneB.store(0, std::memory_order_relaxed);
    g_pred.store(0, std::memory_order_relaxed);

    if(g_nt->num_waiters() != 0) {
      fail("waiter count is not zero at the beginning of a round");
    }

    // ------------------------------------------------ phase A
    g_startA.store(r, std::memory_order_release);

    if(!wait_until([&]{ return g_arrived.load(std::memory_order_acquire) == P; },
                   per_wait)) {
      fail("phase A: threads never reached prepare_wait (stuck/deadlock)");
    }

    // let every arrived thread settle inside commit_wait
    std::this_thread::sleep_for(microseconds(500));

    if(g_woken.load(std::memory_order_acquire) != 0) {
      fail("phase A: a thread returned from commit_wait before any notification");
    }
    if(g_nt->num_waiters() < P) {
      fail("phase A: notifier reports fewer waiters than committed threads");
    }

    g_nt->notify_all();

    if(!wait_until([&]{ return g_woken.load(std::memory_order_acquire) == P; },
                   per_wait)) {
      std::fprintf(stderr, "  woke %zu of %zu\n",
                   g_woken.load(std::memory_order_acquire), P);
      fail("phase A: lost wakeup - notify_all() did not wake all committed waiters");
    }

    // make sure nobody else pops out (there is nothing else to wake)
    std::this_thread::sleep_for(microseconds(300));
    if(g_woken.load(std::memory_order_acquire) != P) {
      fail("phase A: unexpected number of wakeups");
    }
    if(g_nt->num_waiters() != 0) {
      fail("phase A: waiter count not restored to zero after all waiters woke up");
    }

    // ------------------------------------------------ phase B (racy)
    g_startB.store(r, std::memory_order_release);

    switch(r % 4) {
      case 0:                                                    break;
      case 1:  std::this_thread::yield();                        break;
      case 2:  std::this_thread::sleep_for(microseconds(50));    break;
      default: std::this_thread::sleep_for(microseconds(200));   break;
    }

    g_pred.store(1, std::memory_order_release);
    g_nt->notify_all();

    if(!wait_until([&]{ return g_doneB.load(std::memory_order_acquire) == g_nthreads; },
                   per_wait)) {
      std::fprintf(stderr, "  finished %zu of %zu\n",
                   g_doneB.load(std::memory_order_acquire), g_nthreads);
      fail("phase B: lost wakeup in the prepare/commit predicate protocol (deadlock)");
    }

    if(g_nt->num_waiters() != 0) {
      fail("phase B: waiter count not restored to zero after the predicate phase");
    }
  }

  // shut the workers down: they are all spinning on g_startA for the next round
  g_stop.store(true, std::memory_order_release);
  g_startB.fetch_add(1, std::memory_order_release);
  g_startA.fetch_add(1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "no bug found after %d rounds\n", r - 1);
  return 0;
}

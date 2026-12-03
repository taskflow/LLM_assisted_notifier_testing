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
// Stress test for lost wakeups in tf::NonblockingNotifier.
//
// Strategy for every round:
//   (1) Poll num_waiters() until *all* worker threads are committed waiters
//       (i.e. they are parked inside commit_wait()).  Only then do we notify,
//       so the notification cannot be "absorbed" by the pre-wait fast path
//       of some thread that has not parked yet.
//   (2) Issue a known number of notifications (notify_all / notify_one x K /
//       notify_n(K) / K concurrent notify_one|notify_n(1) from other threads).
//   (3) Wait, with a timeout, until exactly that many threads have returned
//       from commit_wait().  A timeout means a wakeup was lost / the notifier
//       deadlocked.  More wakeups than notifications is also a bug.
//   (4) Wait, with a timeout, until every thread is a committed waiter again
//       and re-check the exact wake count (once everybody is parked the count
//       can no longer change, so this is an exact test).
//
// Each worker only ever leaves commit_wait() because it was notified (its
// "predicate" is the teardown flag, which is false during the test), hence
//         #wake events == #notifications
// must hold exactly for a correct implementation.  K is chosen as N/2 so that
// at least N/2 >= 2 threads always remain parked; therefore every single
// notification is guaranteed to find a waiter (or a pre-waiter) and must
// produce exactly one wake event.
// ---------------------------------------------------------------------------

using clock_type = std::chrono::steady_clock;

static clock_type::time_point g_start;

static double elapsed_s() {
  return std::chrono::duration<double>(clock_type::now() - g_start).count();
}

static char g_msg[512];

template <typename F>
static bool wait_until(F f, double timeout_s) {
  auto t0 = clock_type::now();
  unsigned spins = 0;
  while(!f()) {
    if(std::chrono::duration<double>(clock_type::now() - t0).count() > timeout_s) {
      return false;
    }
    if(++spins < 1024) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  return true;
}

struct Shared {
  tf::NonblockingNotifier notifier;
  std::atomic<int>  woken {0};
  std::atomic<int>  exited{0};
  std::atomic<bool> stop  {false};
  explicit Shared(size_t n) : notifier(n) {}
};

static void worker_fn(Shared* s, size_t wid) {
  auto& nf = s->notifier;
  for(;;) {
    nf.prepare_wait(wid);
    if(s->stop.load(std::memory_order_seq_cst)) {   // predicate
      nf.cancel_wait(wid);
      break;
    }
    nf.commit_wait(wid);                            // park until notified
    if(s->stop.load(std::memory_order_seq_cst)) {
      break;
    }
    s->woken.fetch_add(1, std::memory_order_seq_cst);
  }
  s->exited.fetch_add(1, std::memory_order_release);
}

int main() {

  g_start = clock_type::now();

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  size_t N = static_cast<size_t>(hw) * 2;
  if(N < 4)  N = 4;
  if(N > 16) N = 16;
  const size_t K = N / 2;                 // 2 <= K <= N/2

  Shared shared(N);
  auto& nf = shared.notifier;

  std::vector<std::thread> workers;
  workers.reserve(N);
  for(size_t i=0; i<N; ++i) {
    workers.emplace_back(worker_fn, &shared, i);
  }

  const int    ROUNDS       = 1000;
  const double TOTAL_BUDGET = 18.0;   // seconds; keeps us well below 25s
  const double TIMEOUT      = 4.0;    // per-phase deadlock timeout

  for(int r = 1; r <= ROUNDS; ++r) {

    if(elapsed_s() > TOTAL_BUDGET) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    // ---- (1) force every thread into the committed waiter state -----------
    if(!wait_until([&]{ return nf.num_waiters() == N; }, TIMEOUT)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: only %zu of %zu threads reached the committed waiter state "
        "within %.1fs (deadlock / stuck in commit_wait)",
        r, nf.num_waiters(), N, TIMEOUT);
      fail(g_msg);
    }

    shared.woken.store(0, std::memory_order_seq_cst);

    // ---- (2) notify ------------------------------------------------------
    const int  mode = r & 3;
    int expected = 0;

    // nothing has been notified yet, so everybody must still be parked
    if(nf.num_waiters() != N) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: a committed waiter left the waiting set although no "
        "notification was issued (%zu of %zu still committed)",
        r, nf.num_waiters(), N);
      fail(g_msg);
    }

    if(mode == 0) {
      expected = static_cast<int>(N);
      nf.notify_all();
    }
    else if(mode == 1) {
      expected = static_cast<int>(K);
      for(size_t i=0; i<K; ++i) {
        nf.notify_one();
      }
    }
    else if(mode == 2) {
      expected = static_cast<int>(K);
      nf.notify_n(K);
    }
    else {
      // K concurrent notifiers, each delivering exactly one notification
      expected = static_cast<int>(K);
      std::atomic<int>  ready{0};
      std::atomic<bool> go{false};
      std::vector<std::thread> notifiers;
      notifiers.reserve(K);
      for(size_t i=0; i<K; ++i) {
        notifiers.emplace_back([&nf, &ready, &go, i]{
          ready.fetch_add(1, std::memory_order_release);
          while(!go.load(std::memory_order_acquire)) {
            std::this_thread::yield();
          }
          if((i & 1) == 0) {
            nf.notify_one();
          }
          else {
            nf.notify_n(1);
          }
        });
      }
      while(ready.load(std::memory_order_acquire) < static_cast<int>(K)) {
        std::this_thread::yield();
      }
      go.store(true, std::memory_order_release);
      for(auto& t : notifiers) {
        t.join();
      }
    }

    // ---- (3) exactly `expected` threads must wake up ---------------------
    if(!wait_until([&]{
         return shared.woken.load(std::memory_order_seq_cst) >= expected;
       }, TIMEOUT)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (mode %d): lost wakeup - issued %d notification(s) to %zu "
        "committed waiters but only %d thread(s) woke up within %.1fs",
        r, mode, expected, N, shared.woken.load(std::memory_order_seq_cst),
        TIMEOUT);
      fail(g_msg);
    }

    if(shared.woken.load(std::memory_order_seq_cst) > expected) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (mode %d): too many wakeups - issued %d notification(s) but "
        "%d thread(s) woke up",
        r, mode, expected, shared.woken.load(std::memory_order_seq_cst));
      fail(g_msg);
    }

    // ---- (4) everybody must return to the committed waiter state ---------
    if(!wait_until([&]{ return nf.num_waiters() == N; }, TIMEOUT)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (mode %d): only %zu of %zu threads returned to the committed "
        "waiter state within %.1fs after %d notification(s) "
        "(stuck in prepare_wait/commit_wait)",
        r, mode, nf.num_waiters(), N, TIMEOUT, expected);
      fail(g_msg);
    }

    // all threads are parked again -> the wake counter is now stable
    std::this_thread::sleep_for(std::chrono::microseconds(300));
    const int w = shared.woken.load(std::memory_order_seq_cst);
    if(w != expected) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d (mode %d): expected exactly %d wakeup(s) for %d "
        "notification(s) but observed %d",
        r, mode, expected, expected, w);
      fail(g_msg);
    }
  }

  // ---- teardown ---------------------------------------------------------
  shared.stop.store(true, std::memory_order_seq_cst);
  auto t0 = clock_type::now();
  while(shared.exited.load(std::memory_order_acquire) < static_cast<int>(N)) {
    nf.notify_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if(std::chrono::duration<double>(clock_type::now() - t0).count() > 5.0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "teardown: only %d of %zu worker threads could be woken up and exited "
        "within 5s (lost wakeup on notify_all)",
        shared.exited.load(std::memory_order_acquire), N);
      fail(g_msg);
    }
  }

  for(auto& t : workers) {
    t.join();
  }

  std::fprintf(stderr, "no bug found (%.2fs)\n", elapsed_s());
  return 0;
}

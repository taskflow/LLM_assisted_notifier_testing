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
// Every round consists of two phases:
//
//   Phase A (deterministic, exact-count check):
//     * all N worker threads are driven into the *committed waiter* state
//       (verified via num_waiters() == N, i.e. every waiter is parked),
//     * the predicate is published and exactly k waiters are notified,
//     * the test asserts that exactly k threads wake up (no more, no fewer)
//       and that exactly N-k committed waiters remain,
//     * the rest is then woken with notify_all().
//
//   Phase B (racy, deadlock check):
//     * the notification is issued while the workers are somewhere inside the
//       prepare_wait() / predicate-recheck / commit_wait() window; by the
//       two-phase protocol *no* thread may be lost, so all N must return.
//
// Every wait is bounded by a timeout so a lost wakeup shows up as a detected
// deadlock instead of a hang.
// ---------------------------------------------------------------------------

namespace {

using clock_type = std::chrono::steady_clock;

constexpr int  NTHREADS       = 8;                              // waiters
constexpr auto WAIT_LIMIT     = std::chrono::milliseconds(5000);// deadlock timeout
constexpr auto ROUND_BUDGET   = std::chrono::milliseconds(10000);// total looping time
constexpr int  MAX_ROUNDS     = 4000;

struct Shared {
  tf::NonblockingNotifier notifier{static_cast<size_t>(NTHREADS)};
  std::atomic<uint64_t>   gen{0};     // round/phase generation
  std::atomic<int>        pred{0};    // user predicate
  std::atomic<int>        woken{0};   // threads that returned from the wait
  std::atomic<bool>       stop{false};
};

// intentionally leaked so that the notifier is never destroyed while worker
// threads may still be touching it after std::exit() from fail().
Shared* S = nullptr;

void worker(int wid) {
  uint64_t mygen = 0;
  for (;;) {
    uint64_t g;
    int spins = 0;
    while ((g = S->gen.load(std::memory_order_acquire)) == mygen) {
      if (S->stop.load(std::memory_order_acquire)) return;
      if (++spins < 128) std::this_thread::yield();
      else std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    mygen = g;
    if (S->stop.load(std::memory_order_acquire)) return;

    // canonical two-phase wait protocol
    S->notifier.prepare_wait(static_cast<size_t>(wid));
    if (S->pred.load(std::memory_order_seq_cst)) {
      S->notifier.cancel_wait(static_cast<size_t>(wid));
    }
    else {
      S->notifier.commit_wait(static_cast<size_t>(wid));
    }
    S->woken.fetch_add(1, std::memory_order_release);
  }
}

template <typename F>
bool wait_for(F&& f, std::chrono::milliseconds limit) {
  const auto deadline = clock_type::now() + limit;
  int spins = 0;
  while (!f()) {
    if (clock_type::now() >= deadline) return false;
    if (++spins < 512) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  return true;
}

inline uint32_t xrand(uint32_t& s) {
  s ^= s << 13; s ^= s >> 17; s ^= s << 5;
  return s;
}

} // namespace

int main() {

  S = new Shared();   // never deleted on purpose

  std::vector<std::thread> threads;
  threads.reserve(NTHREADS);
  for (int i = 0; i < NTHREADS; ++i) {
    threads.emplace_back(worker, i);
  }

  uint32_t rng = 0x9e3779b9u;
  const auto t0 = clock_type::now();
  int round = 0;

  while (round < MAX_ROUNDS && (clock_type::now() - t0) < ROUND_BUDGET) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    // ----------------------------------------------------------------- //
    // Phase A: force every thread into the committed waiter state, then
    //          notify exactly k of them.
    // ----------------------------------------------------------------- //
    S->pred.store(0, std::memory_order_seq_cst);
    S->woken.store(0, std::memory_order_seq_cst);
    S->gen.fetch_add(1, std::memory_order_release);

    if (!wait_for([&]{
          return S->notifier.num_waiters() == static_cast<size_t>(NTHREADS);
        }, WAIT_LIMIT)) {
      fail("timeout: not all threads reached the committed (parked) waiter "
           "state although the predicate is false and nobody notified");
    }

    if (S->woken.load(std::memory_order_acquire) != 0) {
      fail("a thread returned from commit_wait() before any notification "
           "was issued");
    }

    const int mode  = round % 3;
    const int kpart = 1 + ((round / 3) % (NTHREADS - 1));   // 1 .. N-1
    const int k     = (mode == 2) ? NTHREADS : kpart;

    // publish the predicate, then notify
    S->pred.store(1, std::memory_order_seq_cst);
    switch (mode) {
      case 0:
        for (int i = 0; i < k; ++i) S->notifier.notify_one();
        break;
      case 1:
        S->notifier.notify_n(static_cast<size_t>(k));
        break;
      default:
        S->notifier.notify_all();
        break;
    }

    if (!wait_for([&]{
          int w = S->woken.load(std::memory_order_acquire);
          if (w > k) {
            fail("more threads woke up than were notified");
          }
          return w == k;
        }, WAIT_LIMIT)) {
      fail("timeout: lost wakeup - fewer committed waiters woke up than the "
           "number of notifications issued");
    }

    // let the system settle to catch surplus wakeups
    std::this_thread::sleep_for(std::chrono::microseconds(500));

    if (S->woken.load(std::memory_order_acquire) != k) {
      fail("surplus wakeups: threads woke up without being notified");
    }
    if (S->notifier.num_waiters() != static_cast<size_t>(NTHREADS - k)) {
      fail("unexpected number of committed waiters remaining after a partial "
           "notification");
    }

    // release the remaining waiters
    if (k < NTHREADS) {
      S->notifier.notify_all();
    }
    if (!wait_for([&]{
          return S->woken.load(std::memory_order_acquire) == NTHREADS;
        }, WAIT_LIMIT)) {
      fail("timeout: notify_all() failed to wake all remaining committed "
           "waiters (lost wakeup)");
    }
    if (S->notifier.num_waiters() != 0) {
      fail("committed waiters remain although every thread returned from the "
           "wait protocol");
    }

    // ----------------------------------------------------------------- //
    // Phase B: notify while the threads are racing through
    //          prepare_wait() / recheck / commit_wait().
    //          No thread may be lost; expected wakeups = NTHREADS.
    // ----------------------------------------------------------------- //
    S->pred.store(0, std::memory_order_seq_cst);
    S->woken.store(0, std::memory_order_seq_cst);
    S->gen.fetch_add(1, std::memory_order_release);

    const unsigned spin = xrand(rng) % 4000u;
    for (volatile unsigned i = 0; i < spin; ++i) { /* jitter */ }
    if ((xrand(rng) & 7u) == 0u) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    S->pred.store(1, std::memory_order_seq_cst);
    S->notifier.notify_all();

    if (!wait_for([&]{
          int w = S->woken.load(std::memory_order_acquire);
          if (w > NTHREADS) {
            fail("more wakeups than participating threads");
          }
          return w == NTHREADS;
        }, WAIT_LIMIT)) {
      fail("timeout: lost wakeup in the prepare_wait/commit_wait vs notify "
           "race - a thread stayed parked after the predicate was published");
    }
    if (S->notifier.num_waiters() != 0) {
      fail("committed waiters remain after the racy notification phase");
    }
  }

  S->stop.store(true, std::memory_order_release);
  S->gen.fetch_add(1, std::memory_order_release);
  for (auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "no bug found after %d rounds\n", round);
  return 0;
}

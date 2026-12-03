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
// Structure of one round (all N worker threads participate):
//
//   phase A : every thread calls prepare_wait(id), publishes its arrival and
//             then calls commit_wait(id).  The main thread waits until every
//             thread has published its arrival AND until num_waiters() == N,
//             i.e. all threads are committed waiters that recorded the current
//             epoch.  It then verifies that nobody woke up spontaneously,
//             issues exactly ONE notify_all() / notify_n(N) and requires that
//             EXACTLY N threads wake up within a timeout.
//             A single epoch bump must release every registered waiter, so any
//             lost wakeup (notification racing with the parking of a waiter,
//             missing fence, wrong epoch bookkeeping, notify_all bailing out
//             early, ...) shows up as fewer than N wakeups -> timeout -> fail.
//
//   phase B : the same threads run the documented predicate protocol
//             (prepare_wait / predicate re-check / cancel_wait / commit_wait)
//             against a predicate that is set exactly once, followed by a
//             single notify_all().  Again exactly N threads must wake.
//
// Timeouts bound every blocking step, and the whole test is bounded in time.
// ---------------------------------------------------------------------------

namespace {

using std::memory_order_relaxed;
using std::memory_order_acquire;
using std::memory_order_release;
using std::memory_order_seq_cst;
using Clock = std::chrono::steady_clock;

constexpr unsigned STOP = 0xFFFFFFFFu;

// wall-clock budget / per-step timeout
constexpr std::chrono::milliseconds STEP_TIMEOUT{4000};
constexpr std::chrono::milliseconds TOTAL_BUDGET{18000};
constexpr unsigned MAX_ROUNDS = 20000;

size_t               g_N  = 4;
tf::AtomicNotifier*  g_ec = nullptr;    // intentionally leaked (see main)

std::atomic<unsigned> g_gen{0};         // round number that opens phase A
std::atomic<unsigned> g_phaseB{0};      // round number that opens phase B

std::atomic<int>  g_arrivedA{0};        // threads that finished prepare_wait (A)
std::atomic<int>  g_wokeA{0};           // threads that returned from commit_wait (A)
std::atomic<int>  g_arrivedB{0};        // threads that are about to commit_wait (B)
std::atomic<int>  g_wokeB{0};           // threads that left the predicate loop (B)
std::atomic<bool> g_predB{false};       // the user predicate of phase B

Clock::time_point g_t0;

inline bool budget_exhausted() {
  return (Clock::now() - g_t0) > TOTAL_BUDGET;
}

// Bounded wait for a condition; false means "timed out" (i.e. deadlock).
template <typename F>
bool wait_for(F&& cond, std::chrono::milliseconds tmo) {
  const auto deadline = Clock::now() + tmo;
  unsigned spins = 0;
  while(!cond()) {
    if(Clock::now() > deadline) {
      return false;
    }
    if(++spins < 2000) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
  return true;
}

// Make the notification land in different places relative to the parking of
// the waiters: sometimes immediately (racing with _state.wait()), sometimes
// long after every waiter is asleep in the kernel.
void jitter(unsigned r) {
  switch(r % 8u) {
    case 0: case 1: case 2:
      break;                                                   // notify at once
    case 3:
      for(int i = 0; i < 50; ++i) std::this_thread::yield();
      break;
    case 4: {
      volatile int x = 0;
      for(int i = 0; i < 20000; ++i) x += i;
      break;
    }
    case 5:
      std::this_thread::sleep_for(std::chrono::microseconds(20));
      break;
    case 6:
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      break;
    default:
      std::this_thread::sleep_for(std::chrono::milliseconds(1)); // surely parked
      break;
  }
}

void worker(size_t id) {

  for(unsigned r = 1; ; ++r) {

    // ---- wait for the main thread to open phase A of round r --------------
    for(;;) {
      unsigned g = g_gen.load(memory_order_acquire);
      if(g == r)    break;
      if(g == STOP) return;
      std::this_thread::yield();
    }

    // ---- phase A: become a committed waiter and stay there ---------------
    g_ec->prepare_wait(id);
    // published only AFTER prepare_wait: once main observes N arrivals, all
    // N threads have registered and recorded the current epoch.
    g_arrivedA.fetch_add(1, memory_order_release);
    g_ec->commit_wait(id);          // must return after the single notify
    g_wokeA.fetch_add(1, memory_order_release);

    // ---- wait for the main thread to open phase B ------------------------
    for(;;) {
      unsigned p = g_phaseB.load(memory_order_acquire);
      if(p == r)    break;
      if(p == STOP || g_gen.load(memory_order_acquire) == STOP) return;
      std::this_thread::yield();
    }

    // ---- phase B: the documented predicate protocol ----------------------
    while(!g_predB.load(memory_order_seq_cst)) {
      g_ec->prepare_wait(id);
      if(g_predB.load(memory_order_seq_cst)) {
        g_ec->cancel_wait(id);
        break;
      }
      g_arrivedB.fetch_add(1, memory_order_release);
      g_ec->commit_wait(id);
    }
    g_wokeB.fetch_add(1, memory_order_release);
  }
}

} // namespace

int main() {

  g_t0 = Clock::now();

  unsigned hc = std::thread::hardware_concurrency();
  size_t   N  = hc ? static_cast<size_t>(hc) : 4u;
  if(N < 4) N = 4;
  if(N > 8) N = 8;
  g_N = N;

  // Leaked on purpose: fail() uses std::exit() while workers may still run,
  // so we must not let the notifier's destructor (or its assertion) fire on a
  // half-torn-down state.  The final waiter count is checked explicitly.
  g_ec = new tf::AtomicNotifier(N);

  std::vector<std::thread> ts;
  ts.reserve(N);
  for(size_t i = 0; i < N; ++i) {
    ts.emplace_back(worker, i);
  }

  unsigned r = 1;
  for(; r <= MAX_ROUNDS && !budget_exhausted(); ++r) {

    std::fprintf(stderr, "ROUND %u\n", r);

    g_arrivedA.store(0, memory_order_relaxed);
    g_wokeA.store(0, memory_order_relaxed);
    g_arrivedB.store(0, memory_order_relaxed);
    g_wokeB.store(0, memory_order_relaxed);
    g_predB.store(false, memory_order_seq_cst);

    // ================= phase A ==========================================
    g_gen.store(r, memory_order_release);

    // (1) force every thread into the committed waiter state
    if(!wait_for([&]{ return g_arrivedA.load(memory_order_acquire) == (int)N; },
                 STEP_TIMEOUT)) {
      std::fprintf(stderr, "  only %d/%zu threads reached prepare_wait\n",
                   g_arrivedA.load(memory_order_acquire), N);
      fail("phase A: threads never became registered waiters (hang before commit_wait)");
    }
    if(!wait_for([&]{ return g_ec->num_waiters() == N; }, STEP_TIMEOUT)) {
      std::fprintf(stderr, "  num_waiters()=%zu expected=%zu\n",
                   g_ec->num_waiters(), N);
      fail("phase A: notifier waiter count never reached the number of committed waiters");
    }
    if(g_wokeA.load(memory_order_acquire) != 0) {
      fail("phase A: a waiter returned from commit_wait although no notification was issued");
    }

    jitter(r);

    if(g_wokeA.load(memory_order_acquire) != 0) {
      fail("phase A: a waiter returned from commit_wait although no notification was issued");
    }

    // (2) exactly one notification for all N committed waiters
    if(r & 1u) {
      g_ec->notify_all();
    }
    else {
      g_ec->notify_n(N);   // n >= size() -> must behave like notify_all()
    }

    // (3) exactly N threads must wake, within the timeout
    if(!wait_for([&]{ return g_wokeA.load(memory_order_acquire) == (int)N; },
                 STEP_TIMEOUT)) {
      std::fprintf(stderr, "  phase A: %d/%zu waiters woke up, num_waiters()=%zu\n",
                   g_wokeA.load(memory_order_acquire), N, g_ec->num_waiters());
      fail("lost wakeup: notification did not release all committed waiters (phase A)");
    }
    if(g_wokeA.load(memory_order_acquire) != (int)N) {
      fail("phase A: unexpected number of wakeups");
    }
    if(g_ec->num_waiters() != 0) {
      std::fprintf(stderr, "  num_waiters()=%zu after all waiters woke\n",
                   g_ec->num_waiters());
      fail("phase A: waiter count is not zero although every waiter returned");
    }

    // ================= phase B: full predicate protocol ==================
    g_phaseB.store(r, memory_order_release);

    if(!wait_for([&]{ return g_arrivedB.load(memory_order_acquire) >= (int)N; },
                 STEP_TIMEOUT)) {
      std::fprintf(stderr, "  only %d/%zu threads reached commit_wait\n",
                   g_arrivedB.load(memory_order_acquire), N);
      fail("phase B: threads never became registered waiters (hang before commit_wait)");
    }
    if(!wait_for([&]{ return g_ec->num_waiters() == N; }, STEP_TIMEOUT)) {
      std::fprintf(stderr, "  num_waiters()=%zu expected=%zu\n",
                   g_ec->num_waiters(), N);
      fail("phase B: notifier waiter count never reached the number of committed waiters");
    }
    if(g_wokeB.load(memory_order_acquire) != 0) {
      fail("phase B: a waiter left the wait loop although the predicate was still false");
    }

    jitter(r + 3u);

    // predicate first, then one notification -- as documented
    g_predB.store(true, memory_order_seq_cst);
    g_ec->notify_all();

    if(!wait_for([&]{ return g_wokeB.load(memory_order_acquire) == (int)N; },
                 STEP_TIMEOUT)) {
      std::fprintf(stderr, "  phase B: %d/%zu waiters woke up, num_waiters()=%zu\n",
                   g_wokeB.load(memory_order_acquire), N, g_ec->num_waiters());
      fail("lost wakeup: notify_all did not release all committed waiters (phase B)");
    }
    if(g_wokeB.load(memory_order_acquire) != (int)N) {
      fail("phase B: unexpected number of wakeups");
    }
    if(!wait_for([&]{ return g_ec->num_waiters() == 0; }, STEP_TIMEOUT)) {
      std::fprintf(stderr, "  num_waiters()=%zu after all waiters woke\n",
                   g_ec->num_waiters());
      fail("phase B: waiter count is not zero although every waiter returned");
    }
  }

  // ---- shut the workers down -------------------------------------------
  g_phaseB.store(STOP, memory_order_release);
  g_gen.store(STOP, memory_order_release);
  for(auto& t : ts) {
    t.join();
  }

  if(g_ec->num_waiters() != 0) {
    fail("final: notifier waiter count is not zero after all threads finished");
  }

  std::fprintf(stderr,
    "no bug found: %u rounds, %zu threads, exactly %zu wakeups per notification\n",
    r - 1, N, N);

  return 0;
}

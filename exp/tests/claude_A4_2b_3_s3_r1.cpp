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
// What we verify
//
//  (1) liveness   : a notify issued between prepare_wait() and commit_wait()
//                   must wake the waiter (classic two-phase window).
//  (2) book-keep. : every prepare_wait() must be undone by exactly one
//                   commit_wait() or cancel_wait().  Hence
//                      num_waiters() <= #threads that may be inside a window
//                      num_waiters() == 0 once all of them finished
//                   and ~AtomicNotifier() must not trip its own assertion.
//
// (2) is what the previous test missed: it leaked every notifier (so the
// destructor assertion never ran) and never queried num_waiters().
// ---------------------------------------------------------------------------

namespace {

using Clock = std::chrono::steady_clock;
Clock::time_point g_start;

inline double elapsed() {
  return std::chrono::duration<double>(Clock::now() - g_start).count();
}
inline bool timeup(double sec) { return elapsed() >= sec; }

inline double since_ms(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

inline void busy(unsigned k) {
  for(volatile unsigned i = 0; i < k; ++i) { }
}

// bounded wait for a monotone counter
bool wait_ge(std::atomic<int>& a, int want, int ms) {
  auto t0 = Clock::now();
  long spins = 0;
  while(a.load(std::memory_order_acquire) < want) {
    if((++spins & 0xFF) == 0) {
      if(since_ms(t0) >= ms) return false;
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

[[noreturn]] void fail_count(size_t got, const char* where) {
  std::fprintf(stderr, "num_waiters() == %zu at %s (expected 0)\n", got, where);
  fail("AtomicNotifier: the internal waiter count is not restored -- "
       "commit_wait() returns without decrementing the waiter counter, so "
       "every prepare_wait()/commit_wait() pair leaks one waiter. The notifier "
       "stays forever in the 'has waiters' state (endless spurious futex "
       "wakeups) and its destructor assertion (_state & WAITER_MASK) == 0 "
       "would fire");
}

void check_zero(tf::AtomicNotifier& n, const char* where) {
  size_t c = n.num_waiters();
  if(c != 0) fail_count(c, where);
}

// ---------------------------------------------------------------------------
// Phase A: N waiters are parked inside the prepare/commit window, the notify
// is issued strictly inside that window.  Checks liveness *and* the counter.
// ---------------------------------------------------------------------------
void phase_A(size_t N, int kind, unsigned spin) {

  tf::AtomicNotifier n(N);                 // on the stack: destructor runs!

  std::atomic<int> pred{0}, inwin{0}, released{0}, done{0}, overflow{0};

  std::vector<std::thread> ts;
  ts.reserve(N);

  for(size_t i = 0; i < N; ++i) {
    ts.emplace_back([&, i]{
      n.prepare_wait(i);
      if(pred.load(std::memory_order_acquire)) {       // legal fast path
        n.cancel_wait(i);
        done.fetch_add(1, std::memory_order_release);
        return;
      }
      inwin.fetch_add(1, std::memory_order_release);
      wait_ge(released, 1, 3000);                      // stay in the window
      busy(spin);
      n.commit_wait(i);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  wait_ge(inwin, static_cast<int>(N), 3000);           // best effort

  // live invariant: at most N outstanding prepare_wait()
  if(n.num_waiters() > N) overflow.store(1);

  pred.store(1, std::memory_order_release);
  switch(kind) {
    case 0:  n.notify_all();  break;
    case 1:  n.notify_n(N);   break;
    default: for(size_t i = 0; i < N; ++i) n.notify_one(); break;
  }
  released.store(1, std::memory_order_release);

  if(!wait_ge(done, static_cast<int>(N), 4000)) {
    // unblock whatever is stuck so that we terminate, then report
    auto t0 = Clock::now();
    while(done.load(std::memory_order_acquire) < static_cast<int>(N) &&
          since_ms(t0) < 2000) {
      n.notify_all();
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
    fail("AtomicNotifier: waiter stuck in commit_wait() although the notifier "
         "set the predicate and notified between prepare_wait() and "
         "commit_wait() (lost wakeup in the two-phase window)");
  }

  for(auto& t : ts) t.join();

  if(overflow.load()) {
    fail("AtomicNotifier: num_waiters() exceeded the number of threads that "
         "ever called prepare_wait() -- the waiter counter is never "
         "decremented by commit_wait()");
  }

  check_zero(n, "phase_A (all waiters joined)");
  // falling off the scope destroys the notifier -> its own assertion runs
}

// ---------------------------------------------------------------------------
// Phase B: churn.  Workers run the canonical loop many times while a notifier
// keeps waking them.  Every iteration is a balanced prepare/commit pair, so
// the counter must stay bounded and end at zero.
// ---------------------------------------------------------------------------
void phase_B(size_t N, int ms, unsigned spin) {

  tf::AtomicNotifier n(N);

  std::atomic<int> pred{0}, started{0}, done{0}, overflow{0};
  std::atomic<size_t> seen{0};

  std::vector<std::thread> ts;
  ts.reserve(N);

  for(size_t i = 0; i < N; ++i) {
    ts.emplace_back([&, i]{
      started.fetch_add(1, std::memory_order_release);
      for(int it = 0; it < 200000; ++it) {
        if(pred.load(std::memory_order_acquire)) break;
        n.prepare_wait(i);
        if(pred.load(std::memory_order_acquire)) {
          n.cancel_wait(i);
          break;
        }
        busy(spin);                     // widen the window
        n.commit_wait(i);
      }
      done.fetch_add(1, std::memory_order_release);
    });
  }

  wait_ge(started, static_cast<int>(N), 3000);

  auto t0 = Clock::now();
  while(since_ms(t0) < ms) {
    n.notify_one();
    size_t c = n.num_waiters();
    if(c > N) { overflow.store(1); seen.store(c); break; }
    std::this_thread::yield();
  }

  pred.store(1, std::memory_order_release);

  auto t1 = Clock::now();
  while(done.load(std::memory_order_acquire) < static_cast<int>(N)) {
    n.notify_all();
    if(since_ms(t1) > 5000) {
      fail("AtomicNotifier: workers never left the prepare/commit loop even "
           "though the predicate was set and notify_all() was issued "
           "repeatedly -- lost wakeup");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }

  for(auto& t : ts) t.join();

  if(overflow.load()) {
    std::fprintf(stderr, "num_waiters() == %zu with only %zu worker(s)\n",
                 seen.load(), N);
    fail("AtomicNotifier: num_waiters() grew beyond the number of worker "
         "threads -- commit_wait() does not decrement the waiter counter");
  }

  check_zero(n, "phase_B (all workers joined)");
}

// ---------------------------------------------------------------------------
// Phase C: single-threaded sanity -- a prepare/commit pair that is woken by a
// helper, plus a pure cancel path.  Both must leave the counter at zero.
// ---------------------------------------------------------------------------
void phase_C() {

  {                                   // cancel path only
    tf::AtomicNotifier n(1);
    n.prepare_wait(0);
    if(n.num_waiters() != 1) {
      fail("AtomicNotifier: prepare_wait() did not register the waiter "
           "(num_waiters() != 1)");
    }
    n.cancel_wait(0);
    check_zero(n, "phase_C (cancel_wait)");
  }

  {                                   // commit path
    tf::AtomicNotifier n(1);
    std::atomic<int> armed{0}, fin{0};

    std::thread w([&]{
      n.prepare_wait(0);
      armed.store(1, std::memory_order_release);
      n.commit_wait(0);
      fin.store(1, std::memory_order_release);
    });

    wait_ge(armed, 1, 3000);
    auto t0 = Clock::now();
    while(fin.load(std::memory_order_acquire) == 0) {
      n.notify_one();
      if(since_ms(t0) > 5000) {
        fail("AtomicNotifier: commit_wait() never returned despite repeated "
             "notify_one() -- lost wakeup");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    w.join();
    check_zero(n, "phase_C (commit_wait)");
  }
}

} // namespace

int main() {

  g_start = Clock::now();

  const int MAX_ROUNDS = 100000;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    if(timeup(18.0)) break;

    phase_C();

    if(timeup(18.0)) break;

    const size_t Ns[3] = {1, 2, 4};
    size_t N = Ns[r % 3];
    phase_A(N, r % 3, static_cast<unsigned>((r % 7) * 40));

    if(timeup(18.0)) break;

    phase_B(1 + static_cast<size_t>(r % 3), 4, static_cast<unsigned>((r % 5) * 20));
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

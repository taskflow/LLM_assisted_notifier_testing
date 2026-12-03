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
// Three phases per round:
//
//   Phase A : every thread is driven into the *committed* waiter state
//             (prepare_wait done, count published, threads parked in
//             commit_wait) and only then a single notify_all() is issued.
//             Exactly N threads must come back out.
//
//   Phase B : the Dekker race.  All threads are released simultaneously and
//             race their prepare_wait()/predicate-check against a single
//             predicate store + single notify.  A correct notifier guarantees
//             that every thread either observes the predicate or is woken;
//             a broken one loses a wakeup and the thread parks forever.
//
//   Phase C : notify_one() on committed waiters must wake at least one thread,
//             and a following notify_all() must release the rest.
//
// Every wait is bounded by a timeout, so a lost wakeup shows up as a reported
// failure instead of a hang.  The whole program is bounded well under 25s.
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static unsigned g_round = 0;

[[noreturn]] static void fail_round(const char* why) {
  static char buf[768];
  std::snprintf(buf, sizeof(buf), "%s [round %u]", why, g_round);
  fail(buf);
}

template <typename Pred>
static bool wait_for(Pred pred, int timeout_ms) {
  const auto deadline = clk::now() + std::chrono::milliseconds(timeout_ms);
  unsigned spins = 0;
  while(!pred()) {
    if(clk::now() >= deadline) return false;
    if(++spins < 256) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  return true;
}

static inline void tiny_stagger(unsigned n) {
  volatile unsigned sink = 0;
  for(unsigned k = 0; k < n; ++k) sink = sink + 1;
  (void)sink;
}

// ---------------------------------------------------------------------------
// Phase A: all waiters committed, then one notify_all(); expect exactly N.
// ---------------------------------------------------------------------------
static void phase_committed_notify_all(size_t N, unsigned round) {

  tf::AtomicNotifier nf(N);
  std::atomic<size_t> ready{0};
  std::atomic<size_t> woke{0};

  std::vector<std::thread> ts;
  ts.reserve(N);
  for(size_t i = 0; i < N; ++i) {
    ts.emplace_back([&nf, &ready, &woke, i]{
      nf.prepare_wait(i);
      ready.fetch_add(1, std::memory_order_seq_cst);   // publish "committed"
      nf.commit_wait(i);                               // must block till notify
      woke.fetch_add(1, std::memory_order_seq_cst);
    });
  }

  // 1) force every thread into the committed waiter state
  if(!wait_for([&]{ return ready.load(std::memory_order_seq_cst) == N; }, 5000)) {
    fail_round("phaseA: threads never reached the committed waiter state");
  }
  // give them time to actually park inside commit_wait()
  std::this_thread::sleep_for(std::chrono::milliseconds(2));

  if(nf.num_waiters() != N) {
    fail_round("phaseA: num_waiters() != number of committed waiters "
               "(waiter count lost or a waiter left commit_wait without a notify)");
  }
  if(woke.load(std::memory_order_seq_cst) != 0) {
    fail_round("phaseA: commit_wait() returned before any notification");
  }

  // 2) single notification
  if(round & 1u) nf.notify_all();
  else           nf.notify_n(N);   // n >= size() -> notify_all path

  // 3) exactly N threads must wake up
  if(!wait_for([&]{ return woke.load(std::memory_order_seq_cst) == N; }, 4000)) {
    static char buf[256];
    std::snprintf(buf, sizeof(buf),
      "phaseA: LOST WAKEUP - only %zu of %zu committed waiters woke after notify_all",
      woke.load(std::memory_order_seq_cst), N);
    fail_round(buf);
  }

  for(auto& t : ts) t.join();

  if(woke.load(std::memory_order_seq_cst) != N) {
    fail_round("phaseA: wrong number of wakeups after notify_all");
  }
  if(nf.num_waiters() != 0) {
    fail_round("phaseA: waiter count not drained after all waiters returned");
  }
}

// ---------------------------------------------------------------------------
// Phase B: the Dekker race (predicate store + notify vs. prepare_wait).
// Every thread must finish: either it observes the predicate, or it is woken.
// ---------------------------------------------------------------------------
static void phase_race(size_t N, unsigned round) {

  tf::AtomicNotifier nf(N);
  std::atomic<int>    pred{0};
  std::atomic<int>    go{0};
  std::atomic<size_t> arrived{0};
  std::atomic<size_t> fastpath{0};
  std::atomic<size_t> blocked{0};
  std::atomic<size_t> done{0};

  std::vector<std::thread> ts;
  ts.reserve(N);
  for(size_t i = 0; i < N; ++i) {
    ts.emplace_back([&, i, round]{
      arrived.fetch_add(1, std::memory_order_seq_cst);
      unsigned s = 0;
      while(go.load(std::memory_order_acquire) == 0) {
        if(++s > 20000u) std::this_thread::yield();
      }
      tiny_stagger(static_cast<unsigned>((i * 13u + round * 7u) % 257u));

      // canonical notifier usage
      if(pred.load(std::memory_order_seq_cst)) {
        fastpath.fetch_add(1, std::memory_order_relaxed);
        done.fetch_add(1, std::memory_order_seq_cst);
        return;
      }
      nf.prepare_wait(i);
      if(pred.load(std::memory_order_seq_cst)) {
        nf.cancel_wait(i);
        fastpath.fetch_add(1, std::memory_order_relaxed);
        done.fetch_add(1, std::memory_order_seq_cst);
        return;
      }
      nf.commit_wait(i);
      blocked.fetch_add(1, std::memory_order_relaxed);
      done.fetch_add(1, std::memory_order_seq_cst);
    });
  }

  if(!wait_for([&]{ return arrived.load(std::memory_order_seq_cst) == N; }, 5000)) {
    fail_round("phaseB: threads never reached the start line");
  }

  go.store(1, std::memory_order_release);
  tiny_stagger((round * 37u) % 601u);

  pred.store(1, std::memory_order_seq_cst);      // predicate first ...
  nf.notify_all();                               // ... then exactly one notify

  if(!wait_for([&]{ return done.load(std::memory_order_seq_cst) == N; }, 4000)) {
    static char buf[256];
    std::snprintf(buf, sizeof(buf),
      "phaseB: LOST WAKEUP - %zu of %zu threads stuck in commit_wait after "
      "predicate store + notify_all (%zu fast-path, %zu woken)",
      N - done.load(std::memory_order_seq_cst), N,
      fastpath.load(std::memory_order_relaxed),
      blocked.load(std::memory_order_relaxed));
    fail_round(buf);
  }

  for(auto& t : ts) t.join();

  if(fastpath.load(std::memory_order_relaxed) +
     blocked.load(std::memory_order_relaxed) != N) {
    fail_round("phaseB: wrong number of completions");
  }
  if(nf.num_waiters() != 0) {
    fail_round("phaseB: waiter count not drained after the race");
  }
}

// ---------------------------------------------------------------------------
// Phase C: notify_one() must wake at least one committed waiter; a following
// notify_all() must release everybody.
// ---------------------------------------------------------------------------
static void phase_notify_one(unsigned /*round*/) {

  const size_t M = 2;
  tf::AtomicNotifier nf(M);
  std::atomic<size_t> ready{0};
  std::atomic<size_t> woke{0};

  std::vector<std::thread> ts;
  ts.reserve(M);
  for(size_t i = 0; i < M; ++i) {
    ts.emplace_back([&nf, &ready, &woke, i]{
      nf.prepare_wait(i);
      ready.fetch_add(1, std::memory_order_seq_cst);
      nf.commit_wait(i);
      woke.fetch_add(1, std::memory_order_seq_cst);
    });
  }

  if(!wait_for([&]{ return ready.load(std::memory_order_seq_cst) == M; }, 5000)) {
    fail_round("phaseC: threads never reached the committed waiter state");
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(1));

  if(woke.load(std::memory_order_seq_cst) != 0) {
    fail_round("phaseC: commit_wait() returned before any notification");
  }

  nf.notify_one();
  if(!wait_for([&]{ return woke.load(std::memory_order_seq_cst) >= 1; }, 4000)) {
    fail_round("phaseC: LOST WAKEUP - notify_one woke no committed waiter");
  }

  nf.notify_all();
  if(!wait_for([&]{ return woke.load(std::memory_order_seq_cst) == M; }, 4000)) {
    fail_round("phaseC: LOST WAKEUP - notify_all did not release the "
               "remaining committed waiter");
  }

  for(auto& t : ts) t.join();

  if(woke.load(std::memory_order_seq_cst) != M) {
    fail_round("phaseC: wrong number of wakeups");
  }
  if(nf.num_waiters() != 0) {
    fail_round("phaseC: waiter count not drained");
  }
}

// ---------------------------------------------------------------------------

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  size_t N = hw < 4u ? 4u : (hw > 8u ? 8u : static_cast<size_t>(hw));

  const auto global_deadline = clk::now() + std::chrono::seconds(18);

  for(unsigned round = 1; round <= 4000u; ++round) {
    g_round = round;
    std::fprintf(stderr, "ROUND %u\n", round);

    phase_committed_notify_all(N, round);
    phase_notify_one(round);
    phase_race(N, round);

    if(clk::now() >= global_deadline) break;
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

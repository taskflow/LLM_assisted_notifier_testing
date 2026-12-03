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
// The notifier under test must satisfy:
//
//   notify_n(N) wakes min(N, #waiting-threads) threads, where "waiting" means
//   both pre-waiters (between prepare_wait() and commit_wait()) and committed
//   (parked) waiters.  A single compare_exchange_weak attempt is NOT a valid
//   implementation: a failed CAS (contention or spurious failure) must be
//   retried, otherwise the notification is lost and parked waiters deadlock.
//
// All rounds below set up a *quiescent* waiting set (every waiter provably
// parked, verified via num_waiters()) before notifying, so the expected number
// of wake-ups is deterministic for a correct implementation.  Nothing but the
// notifier itself can touch the internal state during the measured window.
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static constexpr int  NWAITERS = 8;    // notifier capacity used in this test
static char g_msg[512];

static inline long ms_since(clk::time_point t0) {
  return (long)std::chrono::duration_cast<std::chrono::milliseconds>(clk::now()-t0).count();
}

template <typename F>
static bool spin_until(F f, long ms) {
  auto t0 = clk::now();
  while(!f()) {
    if(ms_since(t0) > ms) return false;
    std::this_thread::yield();
  }
  return true;
}

// release every still-parked waiter with notify_all() (bounded)
static void drain(tf::NonblockingNotifier& nf, std::atomic<int>& done, int total) {
  auto t0 = clk::now();
  while(done.load(std::memory_order_acquire) < total) {
    nf.notify_all();
    if(ms_since(t0) > 3000) {
      fail("parked waiters were never released by repeated notify_all() "
           "(internal state corrupted / lost wakeup)");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

// ---------------------------------------------------------------------------
// 1) deterministic fan-out: K waiters are parked, then a *single* notify_n(M)
//    (with 1 < M < K <= capacity) must release M of them.
// ---------------------------------------------------------------------------
static void round_fanout(tf::NonblockingNotifier& nf, int K, int M) {

  std::atomic<int> done{0};
  std::vector<std::thread> ts;
  ts.reserve((size_t)K);

  for(int i=0; i<K; ++i) {
    ts.emplace_back([&nf, &done, i]{
      nf.prepare_wait((size_t)i);     // predicate is false by construction
      nf.commit_wait((size_t)i);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  if(!spin_until([&]{ return (int)nf.num_waiters() >= K; }, 3000)) {
    fail("waiters never became committed (parked) waiters");
  }

  nf.notify_n((size_t)M);             // exactly one notification, no retries

  if(!spin_until([&]{ return done.load(std::memory_order_acquire) >= M; }, 1500)) {
    std::snprintf(g_msg, sizeof(g_msg),
      "notify_n(%d) released only %d of %d parked waiters: the notifier dropped "
      "notifications instead of waking min(N, #waiters) threads",
      M, done.load(std::memory_order_acquire), K);
    fail(g_msg);
  }

  drain(nf, done, K);
  for(auto& t : ts) t.join();

  if(nf.num_waiters() != 0) {
    fail("waiters still registered after the fan-out round");
  }
}

// ---------------------------------------------------------------------------
// 2) mixed round: P parked waiters plus one thread sitting inside the
//    prepare_wait/commit_wait window.  notify_n(2) must consume the pre-waiter
//    ticket AND wake one parked waiter.
// ---------------------------------------------------------------------------
static void round_mixed(tf::NonblockingNotifier& nf, int P) {

  std::atomic<int> doneP{0}, doneW{0}, armed{0}, released{0};
  std::vector<std::thread> ts;
  ts.reserve((size_t)P);

  for(int i=0; i<P; ++i) {
    ts.emplace_back([&nf, &doneP, i]{
      nf.prepare_wait((size_t)i);
      nf.commit_wait((size_t)i);
      doneP.fetch_add(1, std::memory_order_release);
    });
  }

  if(!spin_until([&]{ return (int)nf.num_waiters() >= P; }, 3000)) {
    fail("waiters never became committed (parked) waiters (mixed round)");
  }

  // one extra thread parks itself in the pre-wait stage and stays there
  std::thread w([&]{
    const size_t wid = (size_t)P;
    nf.prepare_wait(wid);
    armed.store(1, std::memory_order_release);
    while(released.load(std::memory_order_acquire) == 0) {
      std::this_thread::yield();
    }
    nf.commit_wait(wid);                   // must return: ticket was consumed
    doneW.store(1, std::memory_order_release);
  });

  if(!spin_until([&]{ return armed.load(std::memory_order_acquire) == 1; }, 3000)) {
    fail("extra waiter never reached the prepare_wait/commit_wait window");
  }

  nf.notify_n(2);    // 1 pre-waiter + 1 parked waiter must be released

  if(!spin_until([&]{ return doneP.load(std::memory_order_acquire) >= 1; }, 1500)) {
    std::snprintf(g_msg, sizeof(g_msg),
      "notify_n(2) with 1 pre-waiter and %d parked waiters woke no parked waiter: "
      "the remaining notification budget after serving pre-waiters was dropped", P);
    fail(g_msg);
  }

  released.store(1, std::memory_order_release);

  if(!spin_until([&]{ return doneW.load(std::memory_order_acquire) == 1; }, 3000)) {
    fail("lost wakeup: pre-waiter notified by notify_n() inside its window never "
         "returned from commit_wait()");
  }

  drain(nf, doneP, P);
  for(auto& t : ts) t.join();
  w.join();

  if(nf.num_waiters() != 0) {
    fail("waiters still registered after the mixed round");
  }
}

// ---------------------------------------------------------------------------
// 3) contention round: K parked waiters, T threads firing notify_n(1)
//    simultaneously.  Each call must wake one waiter, so T waiters must be
//    released; a CAS that is not retried loses the race and drops wake-ups.
// ---------------------------------------------------------------------------
static void round_storm(tf::NonblockingNotifier& nf, int K, int T) {

  std::atomic<int> done{0};
  std::atomic<int> go{0};
  std::vector<std::thread> ts, ns;
  ts.reserve((size_t)K);
  ns.reserve((size_t)T);

  for(int i=0; i<K; ++i) {
    ts.emplace_back([&nf, &done, i]{
      nf.prepare_wait((size_t)i);
      nf.commit_wait((size_t)i);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  if(!spin_until([&]{ return (int)nf.num_waiters() >= K; }, 3000)) {
    fail("waiters never became committed (parked) waiters (storm round)");
  }

  for(int i=0; i<T; ++i) {
    ns.emplace_back([&nf, &go]{
      while(go.load(std::memory_order_acquire) == 0) { /* tight spin */ }
      nf.notify_n(1);
    });
  }

  go.store(1, std::memory_order_release);
  for(auto& t : ns) t.join();

  if(!spin_until([&]{ return done.load(std::memory_order_acquire) >= T; }, 1500)) {
    std::snprintf(g_msg, sizeof(g_msg),
      "%d concurrent notify_n(1) calls released only %d of %d parked waiters: a "
      "compare_exchange failure under contention dropped the notification instead "
      "of being retried",
      T, done.load(std::memory_order_acquire), K);
    fail(g_msg);
  }

  drain(nf, done, K);
  for(auto& t : ts) t.join();

  if(nf.num_waiters() != 0) {
    fail("waiters still registered after the notify_n storm");
  }
}

// ---------------------------------------------------------------------------
// 4) sanity: notify_one() on a parked waiter must still work (state integrity)
// ---------------------------------------------------------------------------
static void round_sanity(tf::NonblockingNotifier& nf) {

  std::atomic<int> done{0};

  std::thread w([&]{
    nf.prepare_wait(0);
    nf.commit_wait(0);
    done.store(1, std::memory_order_release);
  });

  if(!spin_until([&]{ return nf.num_waiters() >= 1; }, 3000)) {
    fail("waiter never parked (sanity round)");
  }

  nf.notify_one();

  if(!spin_until([&]{ return done.load(std::memory_order_acquire) == 1; }, 3000)) {
    fail("parked waiter was never woken by notify_one(): internal state corrupted");
  }

  w.join();
  if(nf.num_waiters() != 0) {
    fail("waiter still registered after the sanity round");
  }
}

// ---------------------------------------------------------------------------

int main() {

  tf::NonblockingNotifier nf((size_t)NWAITERS);

  const auto t_begin = clk::now();
  const int  MAX_ROUNDS = 400;
  const long BUDGET_MS  = 15000;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    // deterministic fan-out with varying shapes (M always < capacity so that
    // notify_n() does not degenerate into notify_all())
    round_fanout(nf, 2, 2);
    round_fanout(nf, 4, 3);
    round_fanout(nf, NWAITERS, NWAITERS - 1);

    // pre-waiter + parked waiters
    round_mixed(nf, 3);

    // contention on the single-CAS path
    round_storm(nf, NWAITERS, 4);
    round_storm(nf, NWAITERS, 2);

    // integrity check
    round_sanity(nf);

    if(ms_since(t_begin) > BUDGET_MS) {
      break;
    }
  }

  if(nf.num_waiters() != 0) {
    fail("waiters remain registered at the end of the test");
  }

  std::fprintf(stderr, "no bug detected\n");
  return 0;
}

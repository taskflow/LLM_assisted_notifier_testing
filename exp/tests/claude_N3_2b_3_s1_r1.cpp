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
// The reference semantics of notify_n(N) are:
//
//    if (N >= size()) notify_all();
//    else             for (k = 0; k < N; ++k) notify_one();
//
// Hence, with N < size() and M waiters present (pre-waiting or committed),
// min(N, M) waiters must be released.  Every single notify_one() is also
// obliged to release one waiter (it retries its CAS on failure), so N
// concurrent notify_n(1) calls against N parked waiters must release all N.
//
// Every wait below is bounded, so the program can never hang.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  unsigned bounded(unsigned n) { return n ? unsigned(next() % n) : 0u; }
};

inline void busy(unsigned n) {
  for (unsigned i = 0; i < n; ++i) { volatile unsigned v = i; (void)v; }
}

template <typename F>
bool wait_for(F&& f, milliseconds tmo) {
  auto t0 = clk::now();
  unsigned k = 0;
  while (!f()) {
    if (clk::now() - t0 > tmo) return false;
    if ((++k & 255u) == 0) std::this_thread::sleep_for(std::chrono::microseconds(50));
    else std::this_thread::yield();
  }
  return true;
}

// Rescue every thread that may still be blocked, join what we can, then report.
[[noreturn]] void bail(tf::NonblockingNotifier& nf,
                       std::atomic<unsigned>& done, unsigned n,
                       std::vector<std::thread>& ts, const char* why) {
  auto t0 = clk::now();
  while (done.load(std::memory_order_acquire) < n &&
         clk::now() - t0 < std::chrono::seconds(2)) {
    nf.notify_all();
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  if (done.load(std::memory_order_acquire) >= n) {
    for (auto& t : ts) t.join();
  }
  // if some thread is irrecoverably stuck we simply exit without joining
  fail(why);
}

// ---------------------------------------------------------------------------
// Scenario A (deterministic): K committed (parked) waiters, one notify_n(K)
// with K < size().  All K must be released.
// ---------------------------------------------------------------------------
void scenario_parked_notify_n(unsigned K) {

  const size_t cap = K + 2;                 // guarantees K < size() => not notify_all
  tf::NonblockingNotifier nf(cap);
  std::atomic<unsigned> done{0};

  std::vector<std::thread> ts;
  ts.reserve(K);
  for (unsigned i = 0; i < K; ++i) {
    ts.emplace_back([&, i] {
      nf.prepare_wait(i);
      nf.commit_wait(i);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  if (!wait_for([&] { return nf.num_waiters() == size_t(K); }, milliseconds(4000))) {
    bail(nf, done, K, ts, "waiters never became committed waiters inside commit_wait");
  }
  if (done.load(std::memory_order_acquire) != 0) {
    bail(nf, done, K, ts, "commit_wait returned although no notification was issued");
  }

  nf.notify_n(K);

  if (!wait_for([&] { return done.load(std::memory_order_acquire) == K; },
                milliseconds(2000))) {
    bail(nf, done, K, ts,
         "notify_n(K) released fewer than K of the K parked waiters "
         "(notify_n stops after a single wakeup)");
  }

  for (auto& t : ts) t.join();
  if (nf.num_waiters() != 0) {
    fail("waiters still counted as committed after notify_n released them");
  }
}

// ---------------------------------------------------------------------------
// Scenario B: P committed waiters + Q pre-waiters held inside the
// prepare_wait/commit_wait window; one notify_n(P+Q) with P+Q < size().
// All P+Q must be released.
// ---------------------------------------------------------------------------
void scenario_mixed_notify_n(unsigned P, unsigned Q) {

  const size_t cap = P + Q + 2;
  tf::NonblockingNotifier nf(cap);
  std::atomic<unsigned> done{0}, prepared{0};
  std::atomic<int> go{0};

  std::vector<std::thread> ts;
  ts.reserve(P + Q);

  // committed waiters: ids [0, P)
  for (unsigned i = 0; i < P; ++i) {
    ts.emplace_back([&, i] {
      nf.prepare_wait(i);
      nf.commit_wait(i);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  if (!wait_for([&] { return nf.num_waiters() == size_t(P); }, milliseconds(4000))) {
    go.store(1, std::memory_order_release);
    bail(nf, done, P + Q, ts, "waiters never became committed waiters inside commit_wait");
  }

  // pre-waiters: ids [P, P+Q); they stay inside the window until released
  for (unsigned j = 0; j < Q; ++j) {
    const unsigned i = P + j;
    ts.emplace_back([&, i] {
      nf.prepare_wait(i);
      prepared.fetch_add(1, std::memory_order_release);
      auto t0 = clk::now();
      while (go.load(std::memory_order_acquire) == 0 &&
             clk::now() - t0 < std::chrono::seconds(5)) {
        std::this_thread::yield();
      }
      nf.commit_wait(i);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  if (!wait_for([&] { return prepared.load(std::memory_order_acquire) == Q; },
                milliseconds(4000))) {
    go.store(1, std::memory_order_release);
    bail(nf, done, P + Q, ts, "pre-waiters never reached prepare_wait");
  }

  nf.notify_n(P + Q);
  go.store(1, std::memory_order_release);

  if (!wait_for([&] { return done.load(std::memory_order_acquire) == P + Q; },
                milliseconds(2000))) {
    bail(nf, done, P + Q, ts,
         "notify_n(P+Q) left waiters blocked although P+Q waiters were present "
         "(pre-waiters and committed waiters mixed)");
  }

  for (auto& t : ts) t.join();
  if (nf.num_waiters() != 0) {
    fail("waiters still counted as committed after notify_n released them");
  }
}

// ---------------------------------------------------------------------------
// Scenario C: K parked waiters and K *concurrent* notify_n(1) calls.
// Each notify_one-equivalent must retry its CAS until it really popped and
// unparked one waiter, so all K waiters must be released.
// ---------------------------------------------------------------------------
void scenario_concurrent_notify_n1(unsigned K) {

  const size_t cap = K + 2;
  tf::NonblockingNotifier nf(cap);
  std::atomic<unsigned> done{0};

  std::vector<std::thread> ts;
  ts.reserve(K);
  for (unsigned i = 0; i < K; ++i) {
    ts.emplace_back([&, i] {
      nf.prepare_wait(i);
      nf.commit_wait(i);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  if (!wait_for([&] { return nf.num_waiters() == size_t(K); }, milliseconds(4000))) {
    bail(nf, done, K, ts, "waiters never became committed waiters inside commit_wait");
  }

  std::atomic<int> start{0};
  std::vector<std::thread> ns;
  ns.reserve(K);
  for (unsigned i = 0; i < K; ++i) {
    ns.emplace_back([&] {
      auto t0 = clk::now();
      while (start.load(std::memory_order_acquire) == 0 &&
             clk::now() - t0 < std::chrono::seconds(3)) {
        std::this_thread::yield();
      }
      nf.notify_n(1);
    });
  }
  start.store(1, std::memory_order_release);
  for (auto& t : ns) t.join();

  if (!wait_for([&] { return done.load(std::memory_order_acquire) == K; },
                milliseconds(2000))) {
    bail(nf, done, K, ts,
         "K concurrent notify_n(1) calls released fewer than K parked waiters "
         "(a wakeup was dropped when the state CAS failed)");
  }

  for (auto& t : ts) t.join();
  if (nf.num_waiters() != 0) {
    fail("waiters still counted as committed after they had been woken");
  }
}

// ---------------------------------------------------------------------------
// Scenario D: full protocol with a real predicate; the producers use
// notify_n(1) (N < size()).  No published item may be lost.
// ---------------------------------------------------------------------------
void scenario_predicate_stress_notify_n(unsigned W, unsigned nprod,
                                        unsigned items_per_prod, Rng& rng) {

  const size_t cap = W + 2;
  const unsigned total = nprod * items_per_prod;

  tf::NonblockingNotifier nf(cap);
  std::atomic<int> work{0}, stop{0};
  std::atomic<unsigned> taken{0}, exited{0};

  auto try_take = [&]() -> bool {
    int v = work.load(std::memory_order_relaxed);
    while (v > 0) {
      if (work.compare_exchange_weak(v, v - 1, std::memory_order_acq_rel,
                                     std::memory_order_relaxed)) return true;
    }
    return false;
  };

  std::vector<std::thread> cs;
  cs.reserve(W);
  for (unsigned i = 0; i < W; ++i) {
    unsigned seed = unsigned(rng.next() | 1u);
    cs.emplace_back([&, i, seed] {
      Rng r(seed);
      for (;;) {
        if (try_take()) { taken.fetch_add(1, std::memory_order_relaxed); continue; }
        if (stop.load(std::memory_order_acquire)) break;
        nf.prepare_wait(i);
        busy(r.bounded(400));
        if (try_take()) {
          nf.cancel_wait(i);
          taken.fetch_add(1, std::memory_order_relaxed);
          continue;
        }
        if (stop.load(std::memory_order_acquire)) { nf.cancel_wait(i); break; }
        nf.commit_wait(i);
      }
      exited.fetch_add(1, std::memory_order_release);
    });
  }

  std::vector<std::thread> ps;
  ps.reserve(nprod);
  for (unsigned p = 0; p < nprod; ++p) {
    unsigned seed = unsigned(rng.next() | 1u);
    ps.emplace_back([&, seed] {
      Rng r(seed);
      for (unsigned k = 0; k < items_per_prod; ++k) {
        work.fetch_add(1, std::memory_order_release);  // predicate first
        nf.notify_n(1);                                // then notify
        if ((r.next() & 7u) == 0) busy(r.bounded(300));
      }
    });
  }
  for (auto& t : ps) t.join();

  bool consumed = wait_for([&] { return taken.load(std::memory_order_relaxed) == total; },
                           milliseconds(4000));

  // shutdown (also rescues anybody that is stuck)
  stop.store(1, std::memory_order_release);
  bool drained = false;
  auto t0 = clk::now();
  while (clk::now() - t0 < std::chrono::seconds(3)) {
    nf.notify_all();
    if (exited.load(std::memory_order_acquire) == W) { drained = true; break; }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }

  if (!consumed) {
    if (drained) for (auto& t : cs) t.join();
    fail("published items were never consumed: notify_n(1) dropped a wakeup "
         "and a consumer slept with work pending");
  }
  if (!drained) {
    fail("consumers remained blocked despite repeated notify_all during shutdown");
  }

  for (auto& t : cs) t.join();

  if (taken.load(std::memory_order_relaxed) != total || work.load() != 0) {
    fail("item accounting mismatch after the notify_n predicate stress round");
  }
  if (nf.num_waiters() != 0) {
    fail("waiters still counted as committed after all consumers exited");
  }
}

} // namespace

int main() {

  const auto t_start = clk::now();
  const milliseconds budget(8000);

  Rng rng(0xC0FFEE1234567ull);
  int round = 0;

  while (clk::now() - t_start < budget) {
    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    // deterministic: one notify_n(K) must release K parked waiters
    scenario_parked_notify_n(2 + rng.bounded(5));
    scenario_parked_notify_n(4);

    // pre-waiters and committed waiters at the same time
    scenario_mixed_notify_n(1 + rng.bounded(3), 1 + rng.bounded(3));

    // concurrent notify_n(1) calls -> CAS-failure path inside notify_n
    scenario_concurrent_notify_n1(2 + rng.bounded(4));

    // occasionally, the full protocol with a real predicate
    if (round % 6 == 0) {
      scenario_predicate_stress_notify_n(3, 2, 80, rng);
    }
  }

  std::fprintf(stderr, "no bug detected after %d rounds\n", round);
  return 0;
}

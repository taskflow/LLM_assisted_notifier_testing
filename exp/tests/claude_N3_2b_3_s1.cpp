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
// The tests below all aim at the two-phase protocol window
//
//    prepare_wait(wid)   <-- thread published its intent to wait
//        ...             <-- THIS window: a notifier call is interleaved here
//    commit_wait(wid)    <-- thread parks
//
// A notification that is issued after prepare_wait() became visible must never
// be lost: commit_wait() must either return immediately (epoch was bumped by
// the notifier) or park and be unparked.  Every wait below is bounded so the
// program can never hang.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;

// small busy delay used to slide the notifier call across the window
inline void busy(unsigned n) {
  for (unsigned i = 0; i < n; ++i) {
    volatile unsigned v = i;
    (void)v;
  }
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  unsigned bounded(unsigned n) { return n ? unsigned(next() % n) : 0u; }
};

template <typename F>
bool wait_for(F&& f, milliseconds tmo) {
  auto t0 = clk::now();
  unsigned k = 0;
  while (!f()) {
    if (clk::now() - t0 > tmo) return false;
    if ((++k & 127u) == 0) std::this_thread::sleep_for(std::chrono::microseconds(50));
    else std::this_thread::yield();
  }
  return true;
}

constexpr milliseconds kTmo{4000};

// ---------------------------------------------------------------------------
// Scenario A: the waiter is held inside the prepare_wait/commit_wait window,
// then released and allowed to park; the notification is issued only after it
// is a committed waiter.  Also checks that a thread still in the pre-waiting
// stage is not reported as a committed waiter and that commit_wait() does not
// return without any notification.
// ---------------------------------------------------------------------------
void scenario_park_then_notify(bool use_all) {

  tf::NonblockingNotifier nf(1);
  std::atomic<int> reached{0}, go{0}, done{0};

  std::thread t([&] {
    nf.prepare_wait(0);
    reached.store(1, std::memory_order_release);
    // stay inside the window until released (bounded)
    auto s0 = clk::now();
    while (go.load(std::memory_order_acquire) == 0 &&
           clk::now() - s0 < std::chrono::seconds(5)) {
      std::this_thread::yield();
    }
    nf.commit_wait(0);
    done.store(1, std::memory_order_release);
  });

  if (!wait_for([&] { return reached.load(std::memory_order_acquire) == 1; }, kTmo)) {
    fail("waiter never reached prepare_wait");
  }

  if (nf.num_waiters() != 0) {
    fail("a thread inside the prepare_wait/commit_wait window is reported as a committed waiter");
  }
  if (done.load(std::memory_order_acquire) != 0) {
    fail("commit_wait completed although the waiter was still held before commit_wait");
  }

  go.store(1, std::memory_order_release);

  if (!wait_for([&] {
        return done.load(std::memory_order_acquire) == 1 || nf.num_waiters() == 1;
      }, kTmo)) {
    fail("commit_wait neither parked nor returned although no notification was issued");
  }
  if (done.load(std::memory_order_acquire) == 1) {
    fail("commit_wait returned although no notification was ever issued");
  }

  if (use_all) nf.notify_all(); else nf.notify_one();

  if (!wait_for([&] { return done.load(std::memory_order_acquire) == 1; }, kTmo)) {
    fail("a committed (parked) waiter was never woken by notify");
  }

  t.join();
  if (nf.num_waiters() != 0) {
    fail("waiter is still counted as a committed waiter after having been woken");
  }
}

// ---------------------------------------------------------------------------
// Scenario B: the notifier call is interleaved *inside* the window between
// prepare_wait and commit_wait.  The delays d1/d2 slide the notification
// across the whole transition: before commit_wait starts, while commit_wait
// computes/CASes its epoch, and just after the waiter parked.
// ---------------------------------------------------------------------------
void scenario_notify_in_window(unsigned d1, unsigned d2, int kind) {

  tf::NonblockingNotifier nf(1);
  std::atomic<int> reached{0}, done{0};

  std::thread t([&] {
    nf.prepare_wait(0);
    reached.store(1, std::memory_order_release);   // window opens here
    busy(d1);
    nf.commit_wait(0);
    done.store(1, std::memory_order_release);
  });

  if (!wait_for([&] { return reached.load(std::memory_order_acquire) == 1; }, kTmo)) {
    fail("waiter never reached prepare_wait");
  }

  // the prepare_wait effect is guaranteed to be visible to us now
  busy(d2);
  if ((d2 & 3u) == 0) std::this_thread::yield();

  if (kind == 0) nf.notify_one(); else nf.notify_all();

  if (!wait_for([&] { return done.load(std::memory_order_acquire) == 1; }, kTmo)) {
    fail("notification issued between prepare_wait and commit_wait was lost "
         "(waiter stuck inside commit_wait)");
  }

  t.join();
  if (nf.num_waiters() != 0) {
    fail("waiter is still counted as a committed waiter after being notified");
  }
}

// ---------------------------------------------------------------------------
// Scenario C: several waiters are simultaneously somewhere between
// prepare_wait and commit_wait (some may already have parked) when the
// notification arrives.  Since all of them completed prepare_wait before the
// notification, all of them must be released.
// ---------------------------------------------------------------------------
void scenario_multi_window(unsigned W, Rng& rng, int mode) {

  tf::NonblockingNotifier nf(W);
  std::atomic<unsigned> prepared{0}, done{0};
  std::vector<unsigned> d(W);
  for (unsigned i = 0; i < W; ++i) d[i] = rng.bounded(2000);

  std::vector<std::thread> ts;
  ts.reserve(W);
  for (unsigned i = 0; i < W; ++i) {
    ts.emplace_back([&, i] {
      nf.prepare_wait(i);
      prepared.fetch_add(1, std::memory_order_release);
      busy(d[i]);
      nf.commit_wait(i);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  if (!wait_for([&] { return prepared.load(std::memory_order_acquire) == W; }, kTmo)) {
    fail("not all waiters reached prepare_wait");
  }

  if (mode == 0) {
    nf.notify_all();
  }
  else {
    for (unsigned i = 0; i < W; ++i) nf.notify_one();
  }

  if (!wait_for([&] { return done.load(std::memory_order_acquire) == W; }, kTmo)) {
    fail("some waiters were never released although all of them had completed "
         "prepare_wait before the notification");
  }

  for (auto& th : ts) th.join();
  if (nf.num_waiters() != 0) {
    fail("waiters still counted as committed after all of them were notified");
  }
}

// ---------------------------------------------------------------------------
// Scenario D: full protocol with a real predicate.  Consumers deliberately
// spend time inside the prepare_wait/commit_wait window, while the producer
// publishes an item and notifies, so notifications keep landing in that
// window.  No item may be lost / no consumer may sleep with work pending.
// ---------------------------------------------------------------------------
void scenario_predicate_stress(unsigned W, unsigned items, Rng& rng) {

  tf::NonblockingNotifier nf(W);
  std::atomic<int> work{0};
  std::atomic<int> stop{0};
  std::atomic<unsigned> taken{0};
  std::atomic<unsigned> exited{0};

  auto try_take = [&]() -> bool {
    int v = work.load(std::memory_order_relaxed);
    while (v > 0) {
      if (work.compare_exchange_weak(v, v - 1, std::memory_order_acq_rel,
                                     std::memory_order_relaxed)) {
        return true;
      }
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
        busy(r.bounded(600));                        // sit in the window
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

  for (unsigned k = 0; k < items; ++k) {
    work.fetch_add(1, std::memory_order_release);    // predicate first
    nf.notify_one();                                 // then notify
    if ((rng.next() & 3u) == 0) busy(rng.bounded(400));
  }

  if (!wait_for([&] { return taken.load(std::memory_order_relaxed) == items; }, kTmo)) {
    fail("published items were never consumed: a notification issued during the "
         "prepare_wait/commit_wait window was lost");
  }

  stop.store(1, std::memory_order_release);
  bool ok = false;
  auto s0 = clk::now();
  while (clk::now() - s0 < std::chrono::seconds(3)) {
    nf.notify_all();
    if (exited.load(std::memory_order_acquire) == W) { ok = true; break; }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  if (!ok) fail("consumers remained blocked despite repeated notify_all during shutdown");

  for (auto& th : cs) th.join();

  if (taken.load(std::memory_order_relaxed) != items || work.load() != 0) {
    fail("item accounting mismatch after the predicate stress round");
  }
  if (nf.num_waiters() != 0) {
    fail("waiters still counted as committed after all consumers exited");
  }
}

} // namespace

int main() {

  const auto t_start = clk::now();
  const milliseconds budget(12000);

  Rng rng(0xF00DBEEF12345ull);
  int round = 0;

  while (clk::now() - t_start < budget) {
    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    // baseline: park, then notify
    scenario_park_then_notify((round & 1) != 0);

    // the targeted interleavings: notifier call inside the window
    for (int k = 0; k < 4; ++k) {
      scenario_notify_in_window(rng.bounded(2500), rng.bounded(2500),
                                int(rng.next() & 1));
    }

    // multiple waiters inside the window at the same time
    scenario_multi_window(2u + rng.bounded(4), rng, int(rng.next() & 1));

    // occasionally, the full protocol with a real predicate
    if (round % 8 == 0) {
      scenario_predicate_stress(3, 150, rng);
    }
  }

  std::fprintf(stderr, "no bug detected after %d rounds\n", round);
  return 0;
}

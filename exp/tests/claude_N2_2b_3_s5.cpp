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
// Test: interleave a notification exactly in the prepare_wait/commit_wait gap.
//
// Protocol contract being exercised:
//
//   waiter                                   notifier
//   ------                                   --------
//   prepare_wait(wid)
//   recheck predicate  -> false
//   <<<<<<<<<<<< window >>>>>>>>>>>>         predicate = true
//                                            notify_*()
//   commit_wait(wid)   -> must NOT park forever
//
// A notification issued after prepare_wait() (and after the waiter's last
// predicate re-check) must be observed by commit_wait(), which then has to
// return promptly instead of parking.  If it parks, the wake-up was lost.
// ---------------------------------------------------------------------------

#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

constexpr int  NW        = 4;        // waiters used in the targeted phase
constexpr int  SLOTS_A   = NW + 1;   // notifier capacity (> NW so notify_n
                                     // takes its non-notify_all path)
constexpr auto STUCK_TMO = std::chrono::milliseconds(2500);

inline void tiny_pause() { std::this_thread::yield(); }

// ---------------------------------------------------------------------------
// Phase A: deterministic hit of the prepare_wait -> commit_wait window.
// ---------------------------------------------------------------------------
void phaseA(int round) {

  tf::NonblockingNotifier nf(SLOTS_A);

  std::atomic<int> predicate{0};   // user predicate
  std::atomic<int> arrived  {0};   // waiters that are inside the window
  std::atomic<int> go       {0};   // release waiters into commit_wait
  std::atomic<int> done     {0};   // waiters that returned from commit_wait

  std::atomic<int> saw_predicate_early {0};
  std::atomic<int> missing_predicate   {0};
  std::atomic<int> premature_committed {0};

  const int variant = round & 3;

  std::vector<std::thread> ts;
  ts.reserve(NW + 1);

  // ---------------- waiters ----------------
  for (int i = 0; i < NW; ++i) {
    ts.emplace_back([&, i] {

      nf.prepare_wait(i);

      // Re-check the predicate as required by the protocol.  The notifier
      // only flips it after every waiter reported "arrived", so this must be
      // false here; if it is not, we honour the protocol and cancel.
      if (predicate.load(std::memory_order_seq_cst) != 0) {
        saw_predicate_early.store(1, std::memory_order_relaxed);
        nf.cancel_wait(i);
        done.fetch_add(1, std::memory_order_acq_rel);
        return;
      }

      // We are now inside the prepare_wait/commit_wait window.
      arrived.fetch_add(1, std::memory_order_seq_cst);

      // Stay in the window until the notifier has done its job (variants
      // 0..2), or race directly against it (variant 3).
      while (go.load(std::memory_order_acquire) == 0) {
        tiny_pause();
      }

      nf.commit_wait(i);   // must return: a notification already happened

      if (predicate.load(std::memory_order_seq_cst) == 0) {
        missing_predicate.store(1, std::memory_order_relaxed);
      }
      done.fetch_add(1, std::memory_order_acq_rel);
    });
  }

  // ---------------- notifier ----------------
  ts.emplace_back([&] {
    auto dl = clk::now() + STUCK_TMO;
    while (arrived.load(std::memory_order_seq_cst) != NW) {
      if (clk::now() > dl) break;   // safety valve; main reports the timeout
      tiny_pause();
    }

    // Nobody has called commit_wait() yet, so nobody may be a committed
    // waiter at this point.
    if (nf.num_waiters() != 0) {
      premature_committed.store(1, std::memory_order_relaxed);
    }

    predicate.store(1, std::memory_order_seq_cst);

    switch (variant) {
      case 0:
        nf.notify_all();
        go.store(1, std::memory_order_release);
        break;
      case 1:
        nf.notify_n(NW);                       // NW < capacity -> loop path
        go.store(1, std::memory_order_release);
        break;
      case 2:
        for (int k = 0; k < NW; ++k) nf.notify_one();
        go.store(1, std::memory_order_release);
        break;
      default:
        // let commit_wait() race head-on with the notifications
        go.store(1, std::memory_order_release);
        for (int k = 0; k < NW; ++k) nf.notify_one();
        break;
    }
  });

  // ---------------- observer ----------------
  auto dl = clk::now() + STUCK_TMO;
  while (done.load(std::memory_order_acquire) != NW) {
    if (clk::now() > dl) {
      std::fprintf(stderr,
        "  variant=%d arrived=%d done=%d committed=%zu\n",
        variant, arrived.load(), done.load(), nf.num_waiters());
      fail("lost wake-up: waiter stuck in commit_wait although the "
           "notification was issued inside the prepare_wait/commit_wait window");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  for (auto& t : ts) t.join();

  if (saw_predicate_early.load()) {
    fail("test-internal ordering violated: predicate seen true before all "
         "waiters entered the window (should be impossible)");
  }
  if (premature_committed.load()) {
    fail("num_waiters() reports committed waiters while all waiters are only "
         "in the pre-wait stage (prepare_wait must not commit)");
  }
  if (missing_predicate.load()) {
    fail("waiter returned from commit_wait without observing the predicate "
         "that was published before the notification");
  }
  if (nf.num_waiters() != 0) {
    fail("num_waiters() != 0 after every waiter left commit_wait");
  }
}

// ---------------------------------------------------------------------------
// Phase B: randomized producer/consumer stress in which each consumer widens
// the prepare_wait -> commit_wait window on purpose.  Shutdown relies on a
// single notify_all(), which the two-phase protocol guarantees is enough.
// ---------------------------------------------------------------------------
void phaseB(int round, int ms) {

  constexpr int NC   = 3;   // consumers (waiters)
  constexpr int NPRD = 2;   // producers (notifiers)

  tf::NonblockingNotifier nf(NC);

  std::atomic<int>       items{0};
  std::atomic<int>       stop {0};
  std::atomic<int>       cdone{0};
  std::atomic<long long> consumed{0};

  std::vector<std::thread> cs, ps;
  cs.reserve(NC);
  ps.reserve(NPRD);

  for (int i = 0; i < NC; ++i) {
    cs.emplace_back([&, i] {
      uint32_t rng = 0x9e3779b9u * static_cast<uint32_t>(round * NC + i + 1) + 1u;
      auto rnd = [&] {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
      };

      for (;;) {
        if (stop.load(std::memory_order_seq_cst)) break;

        int  v   = items.load(std::memory_order_relaxed);
        bool got = false;
        while (v > 0) {
          if (items.compare_exchange_weak(v, v - 1,
                                          std::memory_order_acq_rel,
                                          std::memory_order_relaxed)) {
            got = true;
            break;
          }
        }
        if (got) { consumed.fetch_add(1, std::memory_order_relaxed); continue; }

        nf.prepare_wait(i);
        if (items.load(std::memory_order_seq_cst) > 0 ||
            stop.load(std::memory_order_seq_cst)) {
          nf.cancel_wait(i);
          continue;
        }

        // widen the prepare_wait -> commit_wait window
        unsigned d = rnd() & 31u;
        for (unsigned k = 0; k < d; ++k) tiny_pause();

        nf.commit_wait(i);
      }
      cdone.fetch_add(1, std::memory_order_release);
    });
  }

  for (int p = 0; p < NPRD; ++p) {
    ps.emplace_back([&, p] {
      uint32_t rng = 0x85ebca6bu * static_cast<uint32_t>(round * 7 + p + 1) + 3u;
      auto rnd = [&] {
        rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
      };
      while (!stop.load(std::memory_order_relaxed)) {
        items.fetch_add(1, std::memory_order_seq_cst);   // publish predicate
        nf.notify_one();                                 // then notify
        unsigned d = rnd() & 63u;
        for (unsigned k = 0; k < d; ++k) tiny_pause();
      }
    });
  }

  std::this_thread::sleep_for(std::chrono::milliseconds(ms));

  stop.store(1, std::memory_order_seq_cst);
  for (auto& t : ps) t.join();

  nf.notify_all();   // exactly one wake-up: must release every consumer

  auto dl = clk::now() + STUCK_TMO;
  while (cdone.load(std::memory_order_acquire) != NC) {
    if (clk::now() > dl) {
      std::fprintf(stderr, "  cdone=%d committed=%zu items=%d\n",
                   cdone.load(), nf.num_waiters(), items.load());
      fail("lost wake-up under stress: consumer still parked in commit_wait "
           "after the stop predicate was published and notify_all() issued");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  for (auto& t : cs) t.join();

  if (nf.num_waiters() != 0) {
    fail("num_waiters() != 0 after every consumer finished");
  }
}

} // namespace

int main() {

  const auto t0        = clk::now();
  const int  MAX_ROUND = 400;
  const auto BUDGET    = std::chrono::seconds(12);

  for (int r = 1; r <= MAX_ROUND; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    phaseA(r);
    phaseB(r, 3);

    if (clk::now() - t0 > BUDGET) break;
  }

  return 0;
}

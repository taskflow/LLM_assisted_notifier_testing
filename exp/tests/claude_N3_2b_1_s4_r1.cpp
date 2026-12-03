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
// Concurrent lost-wakeup stress test for tf::NonblockingNotifier.
//
// Unlike a quiesced "park everybody, then notify" test, this test keeps the
// notifier permanently in the contended regime:
//
//   * many oversubscribed consumer threads run the *full* two-phase protocol
//     (prepare_wait -> recheck -> cancel_wait | commit_wait), so at any instant
//     some threads are pre-waiters, some are mid-commit (pushing onto the
//     lock-free stack) and some are parked;
//   * several producer threads concurrently publish items and notify, so
//     notify_one()/notify_all() race with prepare_wait/commit_wait/cancel_wait
//     and with each other (CAS losers retry);
//   * randomized delays are injected *inside* the pre-wait window, which is
//     precisely the window in which a lost wakeup can occur.
//
// Oracle (liveness): with the eventcount contract (publish predicate, then
// notify; recheck predicate after prepare_wait) no wakeup may be lost, so every
// produced item must eventually be consumed.  A lost wakeup parks every
// consumer while work is still available -> global progress stops -> the stall
// watchdog fires.  A thread stuck in the epoch-ordering loop of commit_wait
// shows up as a failure to quiesce at the end of a round.
//
// Every wait is bounded; the whole run stays well below 25 seconds.
// ---------------------------------------------------------------------------

#include <cstdint>

namespace {

using Clock = std::chrono::steady_clock;

tf::NonblockingNotifier* g_nf = nullptr;
int g_NC = 0;                 // number of consumers (== notifier size)
int g_NP = 3;                 // number of producers

std::atomic<long long> g_items{0};      // available work items (the predicate)
std::atomic<long long> g_produced{0};   // total items ever published
std::atomic<long long> g_consumed{0};   // total items ever taken
std::atomic<bool>      g_stop{false};
std::atomic<int>       g_cdone{0};      // consumers that exited
std::atomic<int>       g_pdone{0};      // producers done with the current round
std::atomic<uint64_t>  g_gen{0};        // round ticket for producers
std::atomic<int>       g_quota{0};      // items per producer this round
std::atomic<int>       g_mode{0};       // pacing mode this round

thread_local volatile unsigned t_sink = 0;

inline void spin_for(unsigned n) {
  for (unsigned i = 0; i < n; ++i) {
    t_sink = t_sink + 1u;
  }
}

inline uint64_t xs(uint64_t& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

inline bool try_take() {
  long long v = g_items.load(std::memory_order_relaxed);
  while (v > 0) {
    if (g_items.compare_exchange_weak(v, v - 1,
                                      std::memory_order_acq_rel,
                                      std::memory_order_relaxed)) {
      return true;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
void consumer_main(size_t wid) {

  uint64_t s = 0x9E3779B97F4A7C15ull ^ (static_cast<uint64_t>(wid) * 0x100000001B3ull + 1);

  for (;;) {

    if (try_take()) {
      g_consumed.fetch_add(1, std::memory_order_acq_rel);
      continue;
    }

    if (g_stop.load(std::memory_order_acquire)) {
      break;
    }

    // ---- phase 1: announce the intent to wait -------------------------
    g_nf->prepare_wait(wid);

    // Widen the pre-wait window so that concurrent notifications land on a
    // *pre-waiter* (the path a quiesced test never reaches).
    uint64_t r = xs(s);
    switch (r & 15u) {
      case 0:  std::this_thread::yield();                            break;
      case 1:  spin_for(static_cast<unsigned>((r >> 4) & 511u));     break;
      case 2:  spin_for(static_cast<unsigned>((r >> 4) & 63u));      break;
      case 3:  spin_for(static_cast<unsigned>((r >> 4) & 7u));       break;
      default: break;
    }

    // ---- phase 2: re-check the predicate ------------------------------
    if (try_take()) {
      g_nf->cancel_wait(wid);
      g_consumed.fetch_add(1, std::memory_order_acq_rel);
      continue;
    }
    if (g_stop.load(std::memory_order_acquire)) {
      g_nf->cancel_wait(wid);
      break;
    }

    // ---- phase 3: commit and park -------------------------------------
    g_nf->commit_wait(wid);
  }

  g_cdone.fetch_add(1, std::memory_order_release);
}

// ---------------------------------------------------------------------------
void producer_main(int id) {

  uint64_t s = 0xD1B54A32D192ED03ull * static_cast<uint64_t>(id + 1) + 12345u;
  uint64_t mygen = 0;

  for (;;) {

    // wait for the next round
    for (;;) {
      uint64_t g = g_gen.load(std::memory_order_acquire);
      if (g != mygen) { mygen = g; break; }
      if (g_stop.load(std::memory_order_acquire)) { return; }
      std::this_thread::yield();
    }
    if (g_stop.load(std::memory_order_acquire)) {
      return;
    }

    const int quota = g_quota.load(std::memory_order_relaxed);
    const int mode  = g_mode.load(std::memory_order_relaxed);

    for (int i = 0; i < quota; ++i) {

      // publish the predicate, then notify (the eventcount contract)
      g_items.fetch_add(1, std::memory_order_seq_cst);
      g_produced.fetch_add(1, std::memory_order_acq_rel);

      uint64_t r = xs(s);
      if (mode == 2 && (r & 31u) == 0u) {
        g_nf->notify_all();
      }
      else {
        g_nf->notify_one();
      }

      // occasional redundant notification (always legal, never required)
      if ((r & 127u) == 1u) {
        g_nf->notify_one();
      }

      switch (mode) {
        case 0:                                               break; // burst
        case 1:  if ((r & 3u) == 0u) std::this_thread::yield(); break;
        case 2:  spin_for(static_cast<unsigned>((r >> 8) & 255u)); break;
        default: std::this_thread::sleep_for(
                   std::chrono::microseconds(static_cast<int>((r >> 8) & 63u)));
                 break;
      }
    }

    g_pdone.fetch_add(1, std::memory_order_release);
  }
}

} // namespace

// ---------------------------------------------------------------------------
int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  unsigned nc = hw * 2u;                 // oversubscribe -> more preemption
  if (nc < 6u)  nc = 6u;
  if (nc > 16u) nc = 16u;
  g_NC = static_cast<int>(nc);
  g_NP = 3;

  // intentionally leaked: avoids the destructor assertion firing on an
  // abnormal (failure) exit while threads may still be running
  g_nf = new tf::NonblockingNotifier(static_cast<size_t>(g_NC));

  std::vector<std::thread> consumers;
  std::vector<std::thread> producers;
  consumers.reserve(static_cast<size_t>(g_NC));
  producers.reserve(static_cast<size_t>(g_NP));
  for (int i = 0; i < g_NC; ++i) consumers.emplace_back(consumer_main, static_cast<size_t>(i));
  for (int i = 0; i < g_NP; ++i) producers.emplace_back(producer_main, i);

  const auto t0          = Clock::now();
  const auto budget      = std::chrono::seconds(12);         // stop new rounds
  const auto stall_limit = std::chrono::milliseconds(2500);  // no-progress watchdog
  const auto quiesce_lim = std::chrono::milliseconds(2500);

  uint64_t  rng      = 0x243F6A8885A308D3ull;
  long long expected = 0;
  int       round    = 0;

  while (Clock::now() - t0 < budget && round < 1000000) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;

    const int mode = round & 3;
    int quota;
    switch (mode) {
      case 0:  quota = 64 + static_cast<int>(rng % 192u); break;  // burst
      case 1:  quota = 16 + static_cast<int>(rng % 48u);  break;  // yield pacing
      case 2:  quota = 16 + static_cast<int>(rng % 48u);  break;  // spin pacing
      default: quota = 4  + static_cast<int>(rng % 12u);  break;  // sleep pacing
    }

    g_pdone.store(0, std::memory_order_relaxed);
    g_quota.store(quota, std::memory_order_relaxed);
    g_mode.store(mode, std::memory_order_relaxed);
    expected += static_cast<long long>(quota) * g_NP;

    g_gen.fetch_add(1, std::memory_order_release);   // release the producers

    // ---- watchdog: the round must complete, i.e. everything produced in
    //      this round must also be consumed -------------------------------
    {
      auto      last_change = Clock::now();
      long long prev        = -1;
      for (;;) {
        const long long cons = g_consumed.load(std::memory_order_acquire);
        const long long prod = g_produced.load(std::memory_order_acquire);
        const int       pd   = g_pdone.load(std::memory_order_acquire);

        if (pd == g_NP && cons == expected) {
          break;                                       // round complete
        }

        const long long prog = cons + prod + pd;
        if (prog != prev) {
          prev        = prog;
          last_change = Clock::now();
        }
        else if (Clock::now() - last_change > stall_limit) {
          std::fprintf(stderr,
            "  (round %d mode %d: produced %lld, consumed %lld, expected %lld, "
            "items left %lld, producers done %d/%d, committed waiters %zu)\n",
            round, mode, prod, cons, expected,
            g_items.load(std::memory_order_relaxed), pd, g_NP,
            g_nf->num_waiters());
          fail("lost wakeup / stall: no global progress while work was still "
               "available (all consumers parked or a thread stuck in the "
               "wait protocol)");
        }
        std::this_thread::yield();
      }
    }

    // ---- with no work left, every consumer must end up parked -----------
    {
      const auto deadline = Clock::now() + quiesce_lim;
      for (;;) {
        const size_t nw = g_nf->num_waiters();
        if (nw > static_cast<size_t>(g_NC)) {
          std::fprintf(stderr, "  (num_waiters()=%zu > %d consumers)\n", nw, g_NC);
          fail("corrupted waiter bookkeeping: more committed waiters than threads");
        }
        if (nw == static_cast<size_t>(g_NC)) {
          break;
        }
        if (Clock::now() > deadline) {
          std::fprintf(stderr,
            "  (round %d: only %zu/%d consumers parked, items left %lld, "
            "consumed %lld/%lld)\n",
            round, nw, g_NC, g_items.load(std::memory_order_relaxed),
            g_consumed.load(std::memory_order_relaxed), expected);
          fail("idle consumers failed to reach the committed waiter state "
               "(thread stuck inside the wait protocol / spurious busy loop)");
        }
        std::this_thread::yield();
      }
    }

    if (g_items.load(std::memory_order_relaxed) != 0) {
      fail("work items remained unconsumed after the round completed");
    }
  }

  // ---- shutdown ---------------------------------------------------------
  g_stop.store(true, std::memory_order_release);
  g_gen.fetch_add(1, std::memory_order_release);     // release the producers

  for (auto& t : producers) {
    t.join();
  }

  {
    const auto deadline = Clock::now() + std::chrono::seconds(3);
    for (;;) {
      g_nf->notify_all();
      if (g_cdone.load(std::memory_order_acquire) == g_NC) {
        break;
      }
      if (Clock::now() > deadline) {
        std::fprintf(stderr, "  (%d/%d consumers exited, %zu still parked)\n",
                     g_cdone.load(), g_NC, g_nf->num_waiters());
        fail("shutdown deadlock: parked consumers were never woken by notify_all");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }

  for (auto& t : consumers) {
    t.join();
  }

  if (g_nf->num_waiters() != 0) {
    fail("notifier still reports committed waiters after all threads exited");
  }
  if (g_consumed.load() != g_produced.load() || g_items.load() != 0) {
    fail("item accounting mismatch at shutdown");
  }

  std::fprintf(stderr,
               "no bug found after %d rounds (%d consumers, %d producers, "
               "%lld items)\n",
               round, g_NC, g_NP, g_produced.load());
  return 0;
}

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
// Test: interleave a notification into the prepare_wait -> commit_wait window.
//
// Waiter protocol (the documented one):
//
//    if (predicate) act();
//    prepare_wait(wid);
//    if (predicate) { cancel_wait(wid); act(); }
//    <<< WINDOW: announce + spin here so a notifier can interleave >>>
//    commit_wait(wid);
//
// Notifier: items.fetch_add(1); notify_xxx();
//
// Since the waiter re-checked the predicate *before* the window, any notify
// issued afterwards must reach it (pre-wait ticket consumed, or unpark).
// A lost wakeup leaves an item unconsumed forever -> detected by timeout.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

constexpr int NW = 4;   // number of waiter threads == notifier capacity

struct Ctx {
  tf::NonblockingNotifier notifier;
  std::atomic<int>      items      {0};   // the user predicate (work items)
  std::atomic<int>      consumed   {0};
  std::atomic<int>      announced  {0};   // # of times a waiter entered the window
  std::atomic<int>      round_over {1};
  std::atomic<int>      finished   {0};
  std::atomic<int>      gen        {0};
  std::atomic<int>      stop       {0};
  std::atomic<unsigned> wspin      {0};   // width of the window (spin iterations)
  Ctx() : notifier(NW) {}
};

// leaked on purpose: fail() calls std::exit() while waiters may still be
// parked, and we must not run the notifier destructor in that situation.
Ctx* g = nullptr;

inline void cpu_spin(unsigned n) {
  for (volatile unsigned i = 0; i < n; ++i) { /* burn a little time */ }
}

inline uint64_t xrand(uint64_t& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

inline bool try_take() {
  int v = g->items.load(std::memory_order_acquire);
  while (v > 0) {
    if (g->items.compare_exchange_weak(v, v - 1,
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

// tight spin (used to react as fast as possible to an announcement)
bool spin_until_ge(std::atomic<int>& a, int target, std::chrono::microseconds tmo) {
  auto start = clk::now();
  unsigned it = 0;
  for (;;) {
    if (a.load(std::memory_order_acquire) >= target) return true;
    if ((++it & 1023u) == 0) {
      if (clk::now() - start > tmo) return false;
      if (it > 40000u) std::this_thread::yield();
    }
  }
}

// slow-path wait (spin briefly, then sleep)
bool wait_ge(std::atomic<int>& a, int target, std::chrono::milliseconds tmo) {
  auto start = clk::now();
  for (unsigned it = 0; it < 20000u; ++it) {
    if (a.load(std::memory_order_acquire) >= target) return true;
  }
  for (;;) {
    if (a.load(std::memory_order_acquire) >= target) return true;
    if (clk::now() - start > tmo) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

void waiter_fn(int wid) {
  int mygen = 0;
  for (;;) {
    // wait for the next round to start
    int cur = g->gen.load(std::memory_order_acquire);
    while (cur == mygen) {
      g->gen.wait(cur, std::memory_order_acquire);
      cur = g->gen.load(std::memory_order_acquire);
    }
    mygen = cur;
    if (g->stop.load(std::memory_order_acquire)) return;

    for (;;) {
      if (try_take()) {
        g->consumed.fetch_add(1, std::memory_order_acq_rel);
        break;                       // each waiter takes at most one item
      }
      if (g->round_over.load(std::memory_order_acquire)) break;

      g->notifier.prepare_wait(static_cast<size_t>(wid));

      // re-check the predicate; this happens BEFORE the announcement, so any
      // notify observed after this point must not be lost.
      if (g->items.load(std::memory_order_seq_cst) > 0 ||
          g->round_over.load(std::memory_order_seq_cst)) {
        g->notifier.cancel_wait(static_cast<size_t>(wid));
        continue;
      }

      // ---- inside the prepare_wait / commit_wait window ----
      g->announced.fetch_add(1, std::memory_order_seq_cst);
      cpu_spin(g->wspin.load(std::memory_order_relaxed));
      g->notifier.commit_wait(static_cast<size_t>(wid));
      // ------------------------------------------------------
    }

    g->finished.fetch_add(1, std::memory_order_release);
  }
}

} // namespace

int main() {

  g = new Ctx();

  std::vector<std::thread> threads;
  threads.reserve(NW);
  for (int i = 0; i < NW; ++i) threads.emplace_back(waiter_fn, i);

  const auto t0     = clk::now();
  const auto budget = std::chrono::seconds(12);

  uint64_t rng = 0x9e3779b97f4a7c15ull;
  int round = 0;

  while (round < 100000 && (clk::now() - t0) < budget) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    const int mode  = round % 4;
    const int K     = (mode == 0) ? 1 : 1 + static_cast<int>(xrand(rng) % NW);
    const unsigned wspin = static_cast<unsigned>(xrand(rng) % 3000u);
    const unsigned dspin = ((xrand(rng) % 3) == 0)
                         ? static_cast<unsigned>(xrand(rng) % 1500u) : 0u;

    // ---- start the round -------------------------------------------------
    g->items.store(0, std::memory_order_relaxed);
    g->consumed.store(0, std::memory_order_relaxed);
    g->announced.store(0, std::memory_order_relaxed);
    g->finished.store(0, std::memory_order_relaxed);
    g->wspin.store(wspin, std::memory_order_relaxed);
    g->round_over.store(0, std::memory_order_release);
    g->gen.fetch_add(1, std::memory_order_release);
    g->gen.notify_all();

    // ---- interleave notifications into the window ------------------------
    if (mode == 0 || mode == 1) {
      // one item at a time, each notify fired right after a waiter announced
      // that it sits between prepare_wait() and commit_wait().
      for (int i = 0; i < K; ++i) {
        int target = i + 1; if (target > NW) target = NW;
        spin_until_ge(g->announced, target, std::chrono::microseconds(20000));
        cpu_spin(dspin);   // sometimes land after the waiter has parked
        g->items.fetch_add(1, std::memory_order_seq_cst);
        g->notifier.notify_one();
      }
    }
    else {
      // wait until every waiter is in (or past) the window, then bulk-notify
      spin_until_ge(g->announced, NW, std::chrono::microseconds(20000));
      cpu_spin(dspin);
      for (int i = 0; i < K; ++i) g->items.fetch_add(1, std::memory_order_seq_cst);
      if (mode == 2) g->notifier.notify_all();
      else           g->notifier.notify_n(static_cast<size_t>(K));
    }

    // ---- every posted item must be picked up -----------------------------
    if (!wait_ge(g->consumed, K, std::chrono::milliseconds(3000))) {
      std::fprintf(stderr,
        "  mode=%d K=%d consumed=%d announced=%d wspin=%u dspin=%u\n",
        mode, K, g->consumed.load(), g->announced.load(), wspin, dspin);
      fail("lost wakeup: a notification issued between prepare_wait() and "
           "commit_wait() never woke any waiter (item stayed unconsumed)");
    }

    if (g->consumed.load(std::memory_order_acquire) > K) {
      fail("more items consumed than were ever produced");
    }

    // ---- tear the round down ---------------------------------------------
    g->round_over.store(1, std::memory_order_seq_cst);
    g->notifier.notify_all();

    auto tend = clk::now() + std::chrono::milliseconds(3000);
    while (g->finished.load(std::memory_order_acquire) < NW) {
      if (clk::now() > tend) {
        std::fprintf(stderr, "  finished=%d/%d mode=%d K=%d\n",
                     g->finished.load(), NW, mode, K);
        fail("waiter never returned from commit_wait() even after repeated "
             "notify_all() (permanently lost waiter)");
      }
      g->notifier.notify_all();
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }

    // all waiters are back in user code: nobody may still be registered
    if (g->notifier.num_waiters() != 0) {
      fail("num_waiters() != 0 although every waiter left the wait protocol");
    }
    if (g->items.load(std::memory_order_acquire) != 0) {
      fail("items remained unconsumed at the end of the round");
    }
  }

  // ---- shut down -----------------------------------------------------------
  g->stop.store(1, std::memory_order_release);
  g->gen.fetch_add(1, std::memory_order_release);
  g->gen.notify_all();
  for (auto& t : threads) t.join();

  std::fprintf(stderr, "no bug found after %d rounds\n", round);
  return 0;   // g is intentionally leaked
}

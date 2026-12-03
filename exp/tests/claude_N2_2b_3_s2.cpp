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
// Test: interleave notify_one() with the prepare_wait -> commit_wait window.
//
// Protocol used here (the documented one):
//
//   waiter                                     notifier
//   ------------------------------------       ---------------------------
//   if (take_item()) done;                     items++;            (predicate)
//   prepare_wait(wid);                         notify_one();
//   if (take_item()) { cancel_wait(wid); done; }
//   commit_wait(wid);   // park
//
// Every round produces exactly W items (one notify_one per item) and every
// waiter consumes exactly one item, so if the two-phase protocol loses a
// wake-up in the prepare/commit window, some waiter parks forever while an
// item is still available -> the round never completes -> timeout -> fail().
// ---------------------------------------------------------------------------

namespace {

constexpr int    W               = 4;                 // waiters (== notifiers)
constexpr int    MAX_ROUNDS      = 3000;
constexpr auto   START_BUDGET    = std::chrono::seconds(14);  // stop starting rounds
constexpr auto   ROUND_TIMEOUT   = std::chrono::seconds(5);   // per-round patience

inline void relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#else
  std::this_thread::yield();
#endif
}

tf::NonblockingNotifier*  g_nf = nullptr;

std::atomic<int>          g_items{0};          // shared predicate (work items)
std::atomic<uint64_t>     g_round{0};          // round generation
std::atomic<int>          g_inwindow[W];       // waiter i is between prepare/commit
std::atomic<int>          g_done_waiters{0};
std::atomic<int>          g_done_producers{0};
std::atomic<int>          g_takes{0};
std::atomic<bool>         g_stop{false};

// atomically consume one item if available
bool try_take() {
  int c = g_items.load(std::memory_order_acquire);
  while (c > 0) {
    if (g_items.compare_exchange_weak(c, c - 1,
                                      std::memory_order_acq_rel,
                                      std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

// returns false if the test is shutting down
bool wait_for_round(uint64_t& seen, uint64_t& r) {
  for (;;) {
    r = g_round.load(std::memory_order_acquire);
    if (r != seen) break;
    if (g_stop.load(std::memory_order_acquire)) return false;
    std::this_thread::yield();
  }
  seen = r;
  return !g_stop.load(std::memory_order_acquire);
}

void waiter_fn(int id) {
  uint64_t seen = 0, r = 0;
  while (wait_for_round(seen, r)) {
    unsigned iter = 0;
    for (;;) {
      if (try_take()) break;

      g_nf->prepare_wait(static_cast<size_t>(id));

      // announce that we are inside the prepare_wait -> commit_wait window
      g_inwindow[id].store(1, std::memory_order_release);

      // widen the window by a varying amount so notifications land at many
      // different points inside it
      const int spin = static_cast<int>((r * 7u + id * 13u + iter) % 97u) * 8;
      for (int k = 0; k < spin; ++k) relax();

      if (try_take()) {
        g_nf->cancel_wait(static_cast<size_t>(id));
        break;
      }

      g_nf->commit_wait(static_cast<size_t>(id));   // may park here
      ++iter;
    }
    g_takes.fetch_add(1, std::memory_order_relaxed);
    g_done_waiters.fetch_add(1, std::memory_order_release);
  }
}

void producer_fn(int id) {
  uint64_t seen = 0, r = 0;
  while (wait_for_round(seen, r)) {

    const int mode = static_cast<int>((r + static_cast<uint64_t>(id)) % 4u);

    if (mode != 3) {
      // aim the notification at the prepare_wait -> commit_wait window of the
      // waiter with the same index (bounded wait so the round always finishes)
      const auto t0 = std::chrono::steady_clock::now();
      int k = 0;
      while (g_inwindow[id].load(std::memory_order_acquire) == 0) {
        relax();
        if (((++k) & 255) == 0) {
          if (std::chrono::steady_clock::now() - t0 >
              std::chrono::microseconds(300)) {
            break;
          }
          std::this_thread::yield();
        }
      }
    }

    if (mode == 1) {                 // slightly later: likely right at commit
      for (int k = 0; k < 400; ++k) relax();
    }
    else if (mode == 2) {            // much later: waiter should be parked
      std::this_thread::sleep_for(std::chrono::microseconds(60));
    }

    // publish the predicate, then notify (mandatory order)
    g_items.fetch_add(1, std::memory_order_seq_cst);
    g_nf->notify_one();

    g_done_producers.fetch_add(1, std::memory_order_release);
  }
}

} // namespace

int main() {

  tf::NonblockingNotifier nf(W);      // local: not destroyed by std::exit()
  g_nf = &nf;

  for (int i = 0; i < W; ++i) g_inwindow[i].store(0, std::memory_order_relaxed);

  std::vector<std::thread> threads;
  threads.reserve(2 * W);
  for (int i = 0; i < W; ++i) threads.emplace_back(waiter_fn, i);
  for (int i = 0; i < W; ++i) threads.emplace_back(producer_fn, i);

  const auto start = std::chrono::steady_clock::now();

  for (int round = 1; round <= MAX_ROUNDS; ++round) {

    if (std::chrono::steady_clock::now() - start > START_BUDGET) break;

    std::fprintf(stderr, "ROUND %d\n", round);

    g_items.store(0, std::memory_order_relaxed);
    g_takes.store(0, std::memory_order_relaxed);
    g_done_waiters.store(0, std::memory_order_relaxed);
    g_done_producers.store(0, std::memory_order_relaxed);
    for (int i = 0; i < W; ++i) g_inwindow[i].store(0, std::memory_order_relaxed);

    g_round.fetch_add(1, std::memory_order_seq_cst);   // start the round

    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
      const int dw = g_done_waiters.load(std::memory_order_acquire);
      const int dp = g_done_producers.load(std::memory_order_acquire);
      if (dw == W && dp == W) break;
      if (std::chrono::steady_clock::now() - t0 > ROUND_TIMEOUT) {
        std::fprintf(stderr,
                     "  waiters done=%d/%d producers done=%d/%d items=%d\n",
                     dw, W, dp, W, g_items.load(std::memory_order_relaxed));
        fail("lost wake-up: a waiter never returned from the "
             "prepare_wait/commit_wait window although an item and a "
             "matching notify_one() were issued");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    if (g_takes.load(std::memory_order_relaxed) != W) {
      fail("bookkeeping error: number of consumers that finished the round "
           "does not match the number of waiters");
    }
    if (g_items.load(std::memory_order_relaxed) != 0) {
      fail("item leak: items remained unconsumed after all waiters finished "
           "the round");
    }
  }

  g_stop.store(true, std::memory_order_release);
  g_round.fetch_add(1, std::memory_order_seq_cst);

  for (auto& t : threads) t.join();

  // notifier destructor asserts that no waiter/pre-waiter is left behind
  return 0;
}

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
// Lost-wakeup stress test for the two-phase (update-then-check) protocol.
//
//   consumer: try_take() -> prepare_wait() -> RE-CHECK -> cancel/commit_wait()
//   producer: items += k -> notify_*()
//
// The producer and the consumers are released from a common "go" flag with
// independent randomized spin offsets so that the "items += k; notify" pair
// repeatedly lands *inside* the tiny window between a consumer's
// prepare_wait() and its predicate re-check.  That window is exactly what the
// sequentially-consistent fences of the protocol protect; the original test
// never entered it because it notified only after num_waiters() == N.
//
// Per iteration exactly W items are produced and every one of the W consumers
// must consume exactly one.  A correct event count can never deadlock here, so
// a timeout waiting for the W acknowledgements is a lost wakeup.
// ---------------------------------------------------------------------------

namespace {

std::atomic<uint64_t> g_go{0};      // iteration opened by the producer
std::atomic<uint64_t> g_items{0};   // the wait predicate (available items)
std::atomic<uint64_t> g_acks{0};    // consumers that got an item this iteration
std::atomic<uint64_t> g_exited{0};
std::atomic<bool>     g_stop{false};

volatile unsigned g_sink = 0;

inline void spin_delay(unsigned n) {
  unsigned s = g_sink;
  for(unsigned i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
  }
  g_sink = s;
}

// take one item if any is available
inline bool try_take() {
  uint64_t v = g_items.load(std::memory_order_relaxed);
  while(v != 0) {
    if(g_items.compare_exchange_weak(v, v - 1,
         std::memory_order_acq_rel, std::memory_order_relaxed)) {
      return true;
    }
  }
  return false;
}

void consumer(tf::NonblockingNotifier* nf, size_t wid, uint64_t seed) {

  uint64_t rng  = seed * 0x9e3779b97f4a7c15ull + 0x1234567ull;
  uint64_t iter = 1;

  for(;;) {

    // ---- wait for the producer to open this iteration ---------------------
    unsigned spins = 0;
    for(;;) {
      if(g_go.load(std::memory_order_acquire) == iter) {
        break;
      }
      if(g_stop.load(std::memory_order_acquire)) {
        g_exited.fetch_add(1, std::memory_order_release);
        return;
      }
      if(++spins > 20000u) {
        spins = 0;
        std::this_thread::yield();
      }
    }

    // randomized offset -> sweep the prepare_wait/re-check window
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    spin_delay((unsigned)((rng >> 33) & 63u));

    // ---- consume exactly one item, parking when the predicate is false ----
    for(;;) {
      if(try_take()) {
        break;
      }
      nf->prepare_wait(wid);
      // *** the critical re-check: this is the window the fences protect ***
      if(g_items.load(std::memory_order_acquire) != 0) {
        nf->cancel_wait(wid);
        continue;
      }
      nf->commit_wait(wid);     // a lost wakeup parks us here forever
    }

    g_acks.fetch_add(1, std::memory_order_release);
    ++iter;
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  size_t W = (hw > 1) ? (size_t)(hw - 1) : (size_t)1;   // consumer threads
  if(W > 4) W = 4;
  if(W < 2) W = 2;

  // capacity W+1 so that notify_n(W) takes the real (non notify_all) path
  tf::NonblockingNotifier nf(W + 1);

  std::vector<std::thread> ths;
  ths.reserve(W);
  for(size_t i = 0; i < W; ++i) {
    ths.emplace_back(consumer, &nf, i, (uint64_t)i + 1);
  }

  const auto t0          = std::chrono::steady_clock::now();
  const auto budget      = std::chrono::seconds(16);
  const auto ack_timeout = std::chrono::seconds(3);
  const uint64_t ITERS_PER_ROUND = 2000;

  uint64_t iter = 0;
  uint64_t rng  = 0x243f6a8885a308d3ull;
  char msg[512];

  for(uint64_t round = 0; ; ++round) {

    if(std::chrono::steady_clock::now() - t0 > budget) {
      break;
    }

    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)round);

    for(uint64_t k = 0; k < ITERS_PER_ROUND; ++k) {

      uint64_t leftover = g_items.load(std::memory_order_acquire);
      if(leftover != 0) {
        std::snprintf(msg, sizeof(msg),
          "round %llu iter %llu: %llu item(s) left over from the previous "
          "iteration (over-consumption/accounting bug)",
          (unsigned long long)round, (unsigned long long)iter,
          (unsigned long long)leftover);
        fail(msg);
      }

      ++iter;
      g_acks.store(0, std::memory_order_relaxed);
      g_go.store(iter, std::memory_order_release);

      rng = rng * 6364136223846793005ull + 1442695040888963407ull;
      unsigned mode = (unsigned)((rng >> 13) & 3u);

      // randomized offset on the producer side as well
      spin_delay((unsigned)((rng >> 33) & 127u));

      switch(mode) {
        case 0: {
          for(size_t i = 0; i < W; ++i) {
            g_items.fetch_add(1, std::memory_order_release);
            nf.notify_one();
          }
        } break;
        case 1: {
          g_items.fetch_add(W, std::memory_order_release);
          nf.notify_all();
        } break;
        case 2: {
          g_items.fetch_add(W, std::memory_order_release);
          nf.notify_n(W);
        } break;
        default: {
          for(size_t i = 0; i < W; ++i) {
            g_items.fetch_add(1, std::memory_order_release);
            nf.notify_n(1);
          }
        } break;
      }

      // ---- every consumer must get exactly one item ------------------------
      auto     d0    = std::chrono::steady_clock::now();
      unsigned spins = 0;
      while(g_acks.load(std::memory_order_acquire) < W) {
        if((++spins & 1023u) == 0u) {
          if(std::chrono::steady_clock::now() - d0 > ack_timeout) {
            std::snprintf(msg, sizeof(msg),
              "lost wakeup: round %llu iter %llu mode %u: only %llu of %zu "
              "consumer(s) obtained an item within the timeout "
              "(items pending=%llu, committed waiters=%zu)",
              (unsigned long long)round, (unsigned long long)iter, mode,
              (unsigned long long)g_acks.load(std::memory_order_relaxed), W,
              (unsigned long long)g_items.load(std::memory_order_relaxed),
              nf.num_waiters());
            fail(msg);
          }
          std::this_thread::yield();
        }
      }

      uint64_t acks = g_acks.load(std::memory_order_acquire);
      if(acks != W) {
        std::snprintf(msg, sizeof(msg),
          "round %llu iter %llu mode %u: %llu acknowledgements but only %zu "
          "items were produced", (unsigned long long)round,
          (unsigned long long)iter, mode, (unsigned long long)acks, W);
        fail(msg);
      }
    }
  }

  // ---- shutdown -------------------------------------------------------------
  g_stop.store(true, std::memory_order_release);

  auto s0 = std::chrono::steady_clock::now();
  while(g_exited.load(std::memory_order_acquire) != W) {
    nf.notify_all();   // no-op unless somebody is (wrongly) still parked
    if(std::chrono::steady_clock::now() - s0 > std::chrono::seconds(2)) {
      std::snprintf(msg, sizeof(msg),
        "shutdown hang: only %llu of %zu consumers exited; %zu thread(s) are "
        "still parked inside commit_wait() (lost wakeup)",
        (unsigned long long)g_exited.load(std::memory_order_relaxed), W,
        nf.num_waiters());
      fail(msg);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  for(auto& t : ths) {
    t.join();
  }

  if(nf.num_waiters() != 0) {
    fail("waiters still registered after all threads finished");
  }
  if(g_items.load(std::memory_order_relaxed) != 0) {
    fail("items left unconsumed after the test finished");
  }

  std::fprintf(stderr, "OK\n");
  return 0;
}

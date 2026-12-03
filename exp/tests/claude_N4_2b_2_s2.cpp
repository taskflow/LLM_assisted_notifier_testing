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
// Test below
// ---------------------------------------------------------------------------
#include <cstdint>
#include <algorithm>

namespace {

using clk = std::chrono::steady_clock;

inline long long ms_since(clk::time_point t) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - t).count();
}

inline void cpu_spin(unsigned n) {
  for (unsigned i = 0; i < n; ++i) {
    asm volatile("" ::: "memory");
  }
}

struct XorShift {
  uint64_t s;
  explicit XorShift(uint64_t seed) : s(seed | 1ull) {}
  uint64_t next() { uint64_t x = s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; s = x; return x; }
  uint32_t bounded(uint32_t n) { return n ? static_cast<uint32_t>(next() % n) : 0u; }
};

// Delay inserted between prepare_wait() and commit_wait(): this is precisely the
// window in which an incoming notification must be recognized as "already
// notified" by the committing waiter.
inline void window_delay(int profile, XorShift& rng) {
  uint32_t r = rng.bounded(100);
  switch (profile) {
    case 0:
      cpu_spin(rng.bounded(64));
      break;
    case 1:
      if (r < 30) std::this_thread::yield();
      else        cpu_spin(rng.bounded(256));
      break;
    case 2:
      if      (r < 20) std::this_thread::sleep_for(std::chrono::microseconds(1 + rng.bounded(50)));
      else if (r < 60) std::this_thread::yield();
      else             cpu_spin(rng.bounded(128));
      break;
    default:
      if      (r <  5) std::this_thread::sleep_for(std::chrono::microseconds(100));
      else if (r < 50) std::this_thread::yield();
      else             cpu_spin(rng.bounded(512));
      break;
  }
}

std::atomic<int> g_test_done{0};

// ---------------------------------------------------------------------------
// Phase 1: pre-wait storm.
//   W waiters with an always-false predicate hammer prepare_wait/commit_wait,
//   NN notifier threads hammer notify_one()/notify_all() until every waiter is
//   done. A correct notifier can never stall here (the notifiers never stop
//   before all waiters have finished), so any stall is a lost wakeup.
// ---------------------------------------------------------------------------
void storm_phase(int round, unsigned W, unsigned NN, int iters, int profile,
                 long long deadline_ms) {

  tf::NonblockingNotifier nf(W);
  std::atomic<unsigned> done{0};
  std::vector<std::thread> ths;
  ths.reserve(W + NN);

  for (unsigned i = 0; i < W; ++i) {
    ths.emplace_back([&nf, &done, i, iters, profile, round] {
      XorShift rng(0x9E3779B97F4A7C15ull ^ (uint64_t(i) << 32) ^ (uint64_t(round) * 1000003ull));
      for (int k = 0; k < iters; ++k) {
        nf.prepare_wait(i);
        // predicate is deliberately false -> we always intend to block;
        // the delay maximizes the chance the notification lands in the
        // pre-wait window.
        window_delay(profile, rng);
        nf.commit_wait(i);
      }
      done.fetch_add(1, std::memory_order_seq_cst);
    });
  }

  for (unsigned j = 0; j < NN; ++j) {
    ths.emplace_back([&nf, &done, W, j, round] {
      XorShift rng(0xD1B54A32D192ED03ull ^ (uint64_t(j) << 24) ^ (uint64_t(round) * 7919ull));
      uint64_t c = 0;
      while (done.load(std::memory_order_seq_cst) < W) {
        ++c;
        if ((c & 127) == 0) nf.notify_all();
        else                nf.notify_one();
        cpu_spin(1 + rng.bounded(64));
      }
      nf.notify_all();
    });
  }

  auto t0 = clk::now();
  while (done.load(std::memory_order_seq_cst) < W) {
    if (ms_since(t0) > deadline_ms) {
      fail("pre-wait storm stalled: a waiter never returned from commit_wait() "
           "although notifications are being issued continuously (lost wakeup)");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  for (auto& t : ths) t.join();

  if (nf.num_waiters() != 0) {
    fail("waiters still registered in the waiting set after every thread finished");
  }
}

// ---------------------------------------------------------------------------
// Phase 2: canonical producer/consumer usage of the two-phase protocol.
//   Producers publish an item (seq_cst) then notify_one(). Consumers use
//   prepare_wait / re-check / cancel_or_commit. With a correct notifier no
//   notification can be lost, so all items must be consumed.
// ---------------------------------------------------------------------------
void prodcons_phase(int round, unsigned W, unsigned P, int per_producer, int profile,
                    long long deadline_ms) {

  tf::NonblockingNotifier nf(W);
  std::atomic<long long> items{0};
  std::atomic<long long> consumed{0};
  std::atomic<int>       stop{0};
  std::atomic<unsigned>  finished{0};
  const long long total = static_cast<long long>(P) * per_producer;

  std::vector<std::thread> ths;
  ths.reserve(W + P);

  for (unsigned i = 0; i < W; ++i) {
    ths.emplace_back([&, i] {
      XorShift rng(0xA24BAED4963EE407ull ^ (uint64_t(i) << 16) ^ (uint64_t(round) * 104729ull));
      for (;;) {
        // try to take one item
        long long n = items.load(std::memory_order_seq_cst);
        bool took = false;
        while (n > 0) {
          if (items.compare_exchange_weak(n, n - 1, std::memory_order_seq_cst,
                                                    std::memory_order_seq_cst)) {
            took = true;
            break;
          }
        }
        if (took) {
          consumed.fetch_add(1, std::memory_order_seq_cst);
          continue;
        }
        if (stop.load(std::memory_order_seq_cst)) break;

        nf.prepare_wait(i);
        if (items.load(std::memory_order_seq_cst) > 0 ||
            stop.load(std::memory_order_seq_cst)) {
          nf.cancel_wait(i);
          continue;
        }
        window_delay(profile, rng);   // widen the notify-during-prewait window
        nf.commit_wait(i);
      }
      finished.fetch_add(1, std::memory_order_seq_cst);
    });
  }

  for (unsigned p = 0; p < P; ++p) {
    ths.emplace_back([&, p] {
      XorShift rng(0x2545F4914F6CDD1Dull ^ (uint64_t(p) << 40) ^ (uint64_t(round) * 15485863ull));
      for (int k = 0; k < per_producer; ++k) {
        items.fetch_add(1, std::memory_order_seq_cst);
        nf.notify_one();
        // pause so that consumers actually drain and re-enter the wait protocol
        uint32_t r = rng.bounded(100);
        if      (r <  5) std::this_thread::sleep_for(std::chrono::microseconds(1 + rng.bounded(30)));
        else if (r < 40) std::this_thread::yield();
        else             cpu_spin(50 + rng.bounded(400));
      }
    });
  }

  // No extra notifications here: the per-item notify_one() calls must be enough.
  auto t0 = clk::now();
  while (consumed.load(std::memory_order_seq_cst) < total) {
    if (ms_since(t0) > deadline_ms) {
      fail("lost wakeup: items are pending but all consumers stay blocked "
           "even though every item was published with notify_one()");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  stop.store(1, std::memory_order_seq_cst);
  nf.notify_all();

  auto t1 = clk::now();
  while (finished.load(std::memory_order_seq_cst) < W) {
    if (ms_since(t1) > deadline_ms) {
      fail("shutdown stalled: a consumer never returned from the wait protocol "
           "despite repeated notify_all() (lost wakeup)");
    }
    nf.notify_all();   // surplus notifications are always legal
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  for (auto& t : ths) t.join();

  if (nf.num_waiters() != 0) {
    fail("waiters still registered in the waiting set after every thread finished");
  }
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;

  // hard safety net so we never reach the harness timeout
  std::thread([] {
    auto t0 = clk::now();
    while (ms_since(t0) < 23000) {
      if (g_test_done.load(std::memory_order_seq_cst)) return;
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    if (!g_test_done.load(std::memory_order_seq_cst)) {
      fail("global timeout: the test made no progress (threads stuck in the "
           "wait protocol - lost wakeup)");
    }
  }).detach();

  const long long BUDGET_MS = 12000;
  auto T0 = clk::now();

  for (int round = 0; round < 1000000 && ms_since(T0) < BUDGET_MS; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    const int profile = round % 4;

    // oversubscribed waiter set -> many overlapping pre-wait tickets
    unsigned Wstorm = std::min(64u, std::max(4u, hc * 2u)) + (unsigned)(round % 3);
    unsigned NN     = 1u + (unsigned)(round % 2);
    storm_phase(round, Wstorm, NN, /*iters=*/120, profile, /*deadline=*/3500);

    if (ms_since(T0) >= BUDGET_MS + 2000) break;

    unsigned Wpc = std::max(2u, hc) + (unsigned)(round % 3);
    unsigned P   = 1u + (unsigned)(round % 2);
    prodcons_phase(round, Wpc, P, /*per_producer=*/600, profile, /*deadline=*/2500);
  }

  g_test_done.store(1, std::memory_order_seq_cst);
  return 0;
}

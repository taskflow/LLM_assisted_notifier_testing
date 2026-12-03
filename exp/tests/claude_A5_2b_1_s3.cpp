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
// stress test for lost wakeups in tf::AtomicNotifier
// ---------------------------------------------------------------------------

#include <memory>
#include <algorithm>
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::microseconds;
using std::chrono::seconds;

// first error reported by a helper thread (main turns it into fail())
std::atomic<const char*> g_err{nullptr};

void record_err(const char* m) {
  const char* e = nullptr;
  g_err.compare_exchange_strong(e, m, std::memory_order_acq_rel,
                                      std::memory_order_relaxed);
}

inline void cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// poll a predicate until it holds or the timeout expires
template <typename Pred>
bool poll_until(Pred pred, milliseconds tmo) {
  const auto dl = clk::now() + tmo;
  for (;;) {
    if (pred()) return true;
    if (clk::now() >= dl) return pred();
    std::this_thread::sleep_for(microseconds(200));
  }
}

// ---------------------------------------------------------------------------
// Phase A: every thread is committed, then a single notify_all must wake
//          exactly all of them.
// ---------------------------------------------------------------------------
void phase_notify_all(size_t N) {

  tf::AtomicNotifier ec(N);
  std::atomic<size_t> ready{0};
  std::atomic<size_t> woke{0};

  std::vector<std::thread> ts;
  ts.reserve(N);
  for (size_t i = 0; i < N; ++i) {
    ts.emplace_back([&ec, &ready, &woke, i] {
      ec.prepare_wait(i);
      ready.fetch_add(1, std::memory_order_release);
      ec.commit_wait(i);                       // must block until notified
      woke.fetch_add(1, std::memory_order_release);
    });
  }

  // (1) force every thread into the committed waiter state
  if (!poll_until([&] { return ready.load(std::memory_order_acquire) == N; },
                  milliseconds(3000))) {
    fail("phase-all: waiters never reached the committed state");
  }
  // give them time to actually park inside commit_wait
  std::this_thread::sleep_for(milliseconds(20));

  if (woke.load(std::memory_order_acquire) != 0) {
    fail("phase-all: commit_wait returned before any notification was issued");
  }

  ec.notify_all();

  // (2) timeout detects a deadlock caused by a lost wakeup
  if (!poll_until([&] { return woke.load(std::memory_order_acquire) == N; },
                  milliseconds(3000))) {
    std::fprintf(stderr, "  woke=%zu expected=%zu\n",
                 woke.load(std::memory_order_acquire), N);
    fail("phase-all: notify_all did not wake all committed waiters (lost wakeup)");
  }

  for (auto& t : ts) t.join();

  // (3) exactly N wakeups
  if (woke.load(std::memory_order_acquire) != N) {
    fail("phase-all: wrong number of wakeups after notify_all");
  }
}

// ---------------------------------------------------------------------------
// Phase B: every thread is committed, a partial notify_n(k) must wake at least
//          one of them, and the following notify_all must release exactly the
//          rest.
// ---------------------------------------------------------------------------
void phase_notify_n(size_t N, size_t k) {

  tf::AtomicNotifier ec(N);
  std::atomic<size_t> ready{0};
  std::atomic<size_t> woke{0};

  std::vector<std::thread> ts;
  ts.reserve(N);
  for (size_t i = 0; i < N; ++i) {
    ts.emplace_back([&ec, &ready, &woke, i] {
      ec.prepare_wait(i);
      ready.fetch_add(1, std::memory_order_release);
      ec.commit_wait(i);
      woke.fetch_add(1, std::memory_order_release);
    });
  }

  if (!poll_until([&] { return ready.load(std::memory_order_acquire) == N; },
                  milliseconds(3000))) {
    fail("phase-n: waiters never reached the committed state");
  }
  std::this_thread::sleep_for(milliseconds(20));

  if (woke.load(std::memory_order_acquire) != 0) {
    fail("phase-n: commit_wait returned before any notification was issued");
  }

  ec.notify_n(k);

  if (!poll_until([&] { return woke.load(std::memory_order_acquire) >= 1; },
                  milliseconds(3000))) {
    fail("phase-n: notify_n woke no committed waiter at all (lost wakeup)");
  }
  if (woke.load(std::memory_order_acquire) > N) {
    fail("phase-n: more wakeups than waiters");
  }

  ec.notify_all();

  if (!poll_until([&] { return woke.load(std::memory_order_acquire) == N; },
                  milliseconds(3000))) {
    std::fprintf(stderr, "  woke=%zu expected=%zu\n",
                 woke.load(std::memory_order_acquire), N);
    fail("phase-n: notify_all did not release the remaining committed waiters "
         "(lost wakeup)");
  }

  for (auto& t : ts) t.join();

  if (woke.load(std::memory_order_acquire) != N) {
    fail("phase-n: wrong total number of wakeups");
  }
}

// ---------------------------------------------------------------------------
// Phase C: Dekker-style ping-pong.  A notifier thread publishes a predicate and
//          calls notify_one while the waiter arms itself; if the store/load
//          ordering inside notify_one (or prepare_wait) is broken, the waiter
//          parks forever and the handshake deadlocks.
// ---------------------------------------------------------------------------
struct Pair {
  tf::AtomicNotifier              ec{std::size_t(1)};
  alignas(128) std::atomic<unsigned> signal{0};
  alignas(128) std::atomic<unsigned> quit{0};
  alignas(128) std::atomic<uint64_t> acked{0};
  alignas(128) std::atomic<unsigned> exited{0};
  alignas(128) uint64_t              sent{0};
};

void ping_worker(Pair* p) {
  for (;;) {
    if (p->signal.load(std::memory_order_relaxed) == 0 &&
        p->quit.load(std::memory_order_relaxed) == 0) {
      p->ec.prepare_wait(0);
      if (p->signal.load(std::memory_order_relaxed) != 0 ||
          p->quit.load(std::memory_order_relaxed) != 0) {
        p->ec.cancel_wait(0);
      }
      else {
        p->ec.commit_wait(0);                  // committed waiter state
      }
    }
    if (p->signal.load(std::memory_order_relaxed) != 0) {
      p->signal.store(0, std::memory_order_relaxed);
      p->acked.fetch_add(1, std::memory_order_release);
    }
    if (p->quit.load(std::memory_order_relaxed) != 0) break;
  }
  p->exited.store(1, std::memory_order_release);
}

void ping_notifier(Pair* p, size_t iters, unsigned seed, clk::time_point dl) {

  uint64_t it = 0;
  for (it = 1; it <= iters; ++it) {

    if (g_err.load(std::memory_order_relaxed)) { --it; break; }
    if ((it & 255u) == 0 && clk::now() > dl)   { --it; break; }

    // scan the whole arming window of the waiter
    const unsigned d = static_cast<unsigned>(
        ((it * 2654435761u) + seed) & 127u);
    for (unsigned j = 0; j < d; ++j) cpu_pause();

    p->signal.store(1, std::memory_order_relaxed);   // predicate
    p->ec.notify_one();                              // must not be lost

    const auto t0 = clk::now();
    unsigned spins = 0;
    while (p->acked.load(std::memory_order_acquire) < it) {
      cpu_pause();
      if (++spins >= 2000) {
        spins = 0;
        if (clk::now() - t0 > seconds(3)) {
          record_err("ping-pong: waiter never woke after predicate + "
                     "notify_one (lost wakeup / missing fence)");
          p->sent = it;
          return;
        }
        std::this_thread::yield();
      }
    }
  }
  p->sent = (it > iters) ? iters : it;

  // teardown: make sure the worker leaves (retry, teardown is not the target)
  p->quit.store(1, std::memory_order_relaxed);
  p->ec.notify_all();
  const auto t0 = clk::now();
  while (p->exited.load(std::memory_order_acquire) == 0) {
    if (clk::now() - t0 > seconds(3)) {
      record_err("ping-pong: waiter never exited after quit + notify_all "
                 "(lost wakeup)");
      return;
    }
    std::this_thread::sleep_for(microseconds(200));
    p->ec.notify_all();
  }
}

void phase_pingpong(size_t P, size_t iters, clk::time_point dl) {

  std::vector<std::unique_ptr<Pair>> pairs;
  pairs.reserve(P);
  for (size_t i = 0; i < P; ++i) pairs.push_back(std::make_unique<Pair>());

  std::vector<std::thread> ws, ns;
  ws.reserve(P); ns.reserve(P);
  for (size_t i = 0; i < P; ++i) ws.emplace_back(ping_worker, pairs[i].get());
  for (size_t i = 0; i < P; ++i) {
    ns.emplace_back(ping_notifier, pairs[i].get(), iters,
                    static_cast<unsigned>(i * 7919u + 13u), dl);
  }

  for (auto& t : ns) t.join();

  if (const char* e = g_err.load(std::memory_order_acquire)) {
    // some worker may be stuck forever: do NOT join it, just report
    fail(e);
  }

  for (auto& t : ws) t.join();

  for (size_t i = 0; i < P; ++i) {
    if (pairs[i]->acked.load(std::memory_order_acquire) != pairs[i]->sent) {
      fail("ping-pong: number of wakeups differs from number of notifications");
    }
  }
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;

  const size_t N = std::min<size_t>(8, std::max<size_t>(4, hc));
  const size_t P = std::min<size_t>(4, std::max<size_t>(1, hc / 2));
  const size_t K = std::max<size_t>(1, N / 2);

  const auto start  = clk::now();
  const auto budget = milliseconds(15000);

  int round = 0;
  while (clk::now() - start < budget && round < 100000) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    phase_notify_all(N);
    if (clk::now() - start >= budget) break;

    phase_notify_n(N, K);
    if (clk::now() - start >= budget) break;

    phase_pingpong(P, 2000000, clk::now() + milliseconds(300));
  }

  if (const char* e = g_err.load(std::memory_order_acquire)) fail(e);

  std::fprintf(stderr, "no bug found after %d rounds\n", round);
  return 0;
}

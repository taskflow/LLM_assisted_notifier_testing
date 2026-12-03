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
// test below
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::microseconds;
using std::chrono::seconds;

// short architectural pause; used to widen the race windows on purpose
inline void cpu_relax(unsigned n) {
  for (unsigned i = 0; i < n; ++i) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
  }
}

template <typename F>
bool spin_wait(F f, milliseconds timeout) {
  auto t0 = clk::now();
  for (;;) {
    if (f()) return true;
    if (clk::now() - t0 > timeout) return false;
    std::this_thread::sleep_for(microseconds(100));
  }
}

// ---------------------------------------------------------------------------
// Phase A: deterministic protocol / wakeup-delivery check.
//
//   * N threads enter prepare_wait() and then commit_wait() while *no*
//     notification whatsoever is issued.  A correct notifier must park all of
//     them: commit_wait() may only return if this waiter's ticket has been
//     consumed by a notify.  Any early return means the two-phase wait is
//     broken (wakeups can then be silently dropped).
//   * Afterwards exactly N wakeups are issued and all N waiters must wake.
// ---------------------------------------------------------------------------
void phase_A(size_t N, int round) {

  tf::NonblockingNotifier nf(N);

  std::atomic<size_t> prepared{0};
  std::atomic<size_t> woke{0};

  std::vector<std::thread> ts;
  ts.reserve(N);
  for (size_t i = 0; i < N; ++i) {
    ts.emplace_back([&nf, &prepared, &woke, i] {
      nf.prepare_wait(i);
      prepared.fetch_add(1, std::memory_order_release);
      nf.commit_wait(i);                       // must block until notified
      woke.fetch_add(1, std::memory_order_release);
    });
  }

  if (!spin_wait([&] { return prepared.load(std::memory_order_acquire) == N; },
                 milliseconds(5000))) {
    fail("phase A: prepare_wait() did not return for all threads");
  }

  std::this_thread::sleep_for(milliseconds(3));

  if (woke.load(std::memory_order_acquire) != 0) {
    std::fprintf(stderr, "  woke=%zu of %zu with zero notifications\n",
                 woke.load(), N);
    fail("commit_wait() returned although no notification was ever issued "
         "(two-phase wait protocol broken -> wakeups can be lost)");
  }

  // Try to establish the precondition "everybody is really parked".  If the
  // machine is too loaded to reach it, fall back to a lenient wake-up loop so
  // that slow scheduling can never be reported as a bug.
  bool parked = spin_wait([&] { return nf.num_waiters() == N; },
                          milliseconds(2000));

  if (parked) {
    if (woke.load(std::memory_order_acquire) != 0) {
      fail("commit_wait() returned although no notification was ever issued");
    }
    switch (round % 3) {
      case 0:
        nf.notify_all();
        break;
      case 1:
        for (size_t i = 0; i < N; ++i) nf.notify_one();
        break;
      default: {
        size_t h = N / 2;                      // 1 <= h < N  (N >= 2)
        nf.notify_n(h);
        nf.notify_n(N - h);
        break;
      }
    }
    if (!spin_wait([&] { return woke.load(std::memory_order_acquire) == N; },
                   milliseconds(3000))) {
      std::fprintf(stderr, "  woke=%zu of %zu, still parked=%zu\n",
                   woke.load(), N, nf.num_waiters());
      fail("lost wakeup: N notifications did not wake all N parked waiters");
    }
  }
  else {
    if (!spin_wait([&] {
          nf.notify_all();
          return woke.load(std::memory_order_acquire) == N;
        }, milliseconds(3000))) {
      std::fprintf(stderr, "  woke=%zu of %zu, still parked=%zu\n",
                   woke.load(), N, nf.num_waiters());
      fail("lost wakeup: repeated notify_all() did not wake all waiters");
    }
  }

  for (auto& t : ts) t.join();

  if (nf.num_waiters() != 0) {
    fail("phase A: notifier still reports waiters after all threads returned");
  }
}

// ---------------------------------------------------------------------------
// Phase B: producer/consumer stress aimed at the prepare_wait/notify window.
// ---------------------------------------------------------------------------
struct Stress {
  tf::NonblockingNotifier nf;
  std::atomic<long>   pending{0};
  std::atomic<long>   consumed{0};
  std::atomic<bool>   stop{false};
  std::atomic<size_t> done{0};
  unsigned d1, d2, d3;      // widths of the injected race windows
  Stress(size_t n, unsigned a, unsigned b, unsigned c)
    : nf(n), d1(a), d2(b), d3(c) {}
};

void consumer_fn(Stress* s, size_t wid) {
  for (;;) {
    // try to grab one item
    long p = s->pending.load(std::memory_order_acquire);
    bool got = false;
    while (p > 0) {
      if (s->pending.compare_exchange_weak(p, p - 1,
                                           std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
        got = true;
        break;
      }
    }
    if (got) {
      s->consumed.fetch_add(1, std::memory_order_release);
      continue;
    }
    if (s->stop.load(std::memory_order_acquire)) break;

    s->nf.prepare_wait(wid);
    cpu_relax(s->d1);                 // widen window #1
    if (s->pending.load(std::memory_order_acquire) > 0 ||
        s->stop.load(std::memory_order_acquire)) {
      s->nf.cancel_wait(wid);
      continue;
    }
    cpu_relax(s->d2);                 // widen window #2
    s->nf.commit_wait(wid);
  }
  s->done.fetch_add(1, std::memory_order_release);
}

void producer_fn(Stress* s, long n, int mode) {
  long produced = 0;
  while (produced < n) {
    long batch = 1;
    if (mode == 3) {
      batch = 1 + (produced % 3);
      if (produced + batch > n) batch = n - produced;
    }
    s->pending.fetch_add(batch, std::memory_order_release);   // publish
    produced += batch;
    cpu_relax(s->d3);                                         // widen window #3
    if (batch == 1) s->nf.notify_one();
    else            s->nf.notify_n(static_cast<size_t>(batch));

    switch (mode) {
      case 0: break;                                  // back-to-back
      case 1: cpu_relax(30);  break;                  // short pacing
      case 2: cpu_relax(200); break;                  // let consumers park
      default: if ((produced & 31) == 0) std::this_thread::yield(); break;
    }
  }
}

void phase_B(size_t N, int round) {

  static const unsigned D1[4] = {0, 20, 60, 150};
  static const unsigned D2[4] = {0, 10, 40, 120};
  static const unsigned D3[4] = {0, 15, 30,  60};

  Stress s(N, D1[round % 4], D2[(round / 4) % 4], D3[(round / 2) % 4]);

  std::vector<std::thread> cons;
  cons.reserve(N);
  for (size_t i = 0; i < N; ++i) cons.emplace_back(consumer_fn, &s, i);

  const long K    = 1000;
  const int  mode = round % 4;
  const int  P    = (round % 2) ? 2 : 1;    // sometimes two concurrent producers
  const long per  = K / P;
  const long total = per * P;

  std::vector<std::thread> prods;
  prods.reserve(P - 1);
  for (int i = 1; i < P; ++i) prods.emplace_back(producer_fn, &s, per, mode);
  producer_fn(&s, per, mode);
  for (auto& t : prods) t.join();

  if (!spin_wait([&] {
        return s.consumed.load(std::memory_order_acquire) >= total;
      }, milliseconds(3000))) {
    std::fprintf(stderr,
      "  consumed=%ld of %ld, pending=%ld, parked=%zu of %zu\n",
      s.consumed.load(), total, s.pending.load(), s.nf.num_waiters(), N);
    fail("lost wakeup: published work was never consumed although every "
         "publish was followed by a notify");
  }

  if (s.consumed.load(std::memory_order_acquire) != total) {
    fail("phase B: more items consumed than produced");
  }
  if (s.pending.load(std::memory_order_acquire) != 0) {
    fail("phase B: items left pending after all were reported consumed");
  }

  // shutdown: keep notifying until every consumer has left the loop
  s.stop.store(true, std::memory_order_release);
  if (!spin_wait([&] {
        s.nf.notify_all();
        return s.done.load(std::memory_order_acquire) == N;
      }, milliseconds(2000))) {
    std::fprintf(stderr, "  done=%zu of %zu, parked=%zu\n",
                 s.done.load(), N, s.nf.num_waiters());
    fail("lost wakeup: repeated notify_all() failed to release all consumers");
  }

  for (auto& t : cons) t.join();

  if (s.nf.num_waiters() != 0) {
    fail("phase B: notifier still reports waiters after shutdown");
  }
}

} // anonymous namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;

  // small counts -> sharpest pairwise interleavings and maximal park/unpark
  // churn; large counts -> oversubscription and preemption inside the window
  const std::vector<size_t> counts = {
    2, 3, 2, 4,
    static_cast<size_t>(std::min(8u, std::max(2u, hw))),
    static_cast<size_t>(std::min(16u, std::max(2u, 2u * hw)))
  };

  const auto start  = clk::now();
  const auto budget = seconds(10);

  for (int round = 1; round <= 1000000; ++round) {

    if (clk::now() - start > budget) break;

    std::fprintf(stderr, "ROUND %d\n", round);

    const size_t N = counts[(round - 1) % counts.size()];

    phase_A(N, round);
    phase_B(N, round);
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

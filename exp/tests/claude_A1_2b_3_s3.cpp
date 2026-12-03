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
//  Targeted test: notify() delivered inside the prepare_wait -> commit_wait gap
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

constexpr auto TIME_BUDGET = std::chrono::seconds(15);  // total work budget
constexpr auto STALL_LIMIT = std::chrono::seconds(3);   // no-progress timeout
constexpr int  MAX_ROUNDS  = 100000;

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  __asm__ __volatile__("" ::: "memory");
#endif
}

inline void spin(unsigned n) {
  for (unsigned i = 0; i < n; ++i) cpu_relax();
}

inline long long magic(int it) { return 0x5EED00000000LL + it; }

struct Ctx {
  tf::AtomicNotifier    nf;
  const int             nwaiters;
  const int             iters;
  const std::uint32_t   seed;
  std::atomic<unsigned> arrive{0};      // sense-reversing barrier
  std::atomic<unsigned> sense{0};
  std::atomic<int>      pred{0};        // user predicate
  std::atomic<long long> data{0};       // payload published before predicate
  std::atomic<unsigned> progress{0};    // bumped by waiters only
  std::atomic<int>      finished{0};
  std::atomic<int>      bad{0};         // 1 == stale payload
  Ctx(int nw, int it, std::uint32_t sd)
    : nf(static_cast<size_t>(nw)), nwaiters(nw), iters(it), seed(sd) {}
};

// barrier over (nwaiters + 1) threads
void bar(Ctx& c, unsigned& ls) {
  ls ^= 1u;
  const unsigned n = static_cast<unsigned>(c.nwaiters) + 1u;
  if (c.arrive.fetch_add(1u, std::memory_order_acq_rel) == n - 1u) {
    c.arrive.store(0u, std::memory_order_relaxed);
    c.sense.store(ls, std::memory_order_release);
  }
  else {
    while (c.sense.load(std::memory_order_acquire) != ls) cpu_relax();
  }
}

void waiter_fn(Ctx& c, int idx) {
  unsigned ls = 0;
  std::uint32_t rng = 0x9e3779b9u ^ c.seed ^ (static_cast<std::uint32_t>(idx) * 2654435761u);
  if (rng == 0) rng = 1;

  for (int it = 0; it < c.iters; ++it) {
    bar(c, ls);                                    // start of iteration

    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    // delay between prepare_wait() and the predicate re-check
    const unsigned dp = ((static_cast<unsigned>(it) / 768u) % 4u) * 8u + (rng & 7u);
    // delay between the failed predicate re-check and commit_wait()  <-- target
    const unsigned dw = ((static_cast<unsigned>(it) / 96u) % 8u) * 24u + ((rng >> 8) & 31u);

    // canonical two-phase wait protocol
    for (;;) {
      if (c.pred.load(std::memory_order_acquire)) break;
      c.nf.prepare_wait(static_cast<size_t>(idx));
      spin(dp);
      if (c.pred.load(std::memory_order_acquire)) {
        c.nf.cancel_wait(static_cast<size_t>(idx));
        break;
      }
      spin(dw);                                    // <-- the critical window
      c.nf.commit_wait(static_cast<size_t>(idx));  // must not block forever
    }

    // predicate observed => payload published before it must be visible
    if (c.data.load(std::memory_order_relaxed) != magic(it)) {
      c.bad.store(1, std::memory_order_relaxed);
    }

    c.progress.fetch_add(1u, std::memory_order_relaxed);
    bar(c, ls);                                    // end of iteration
  }
  c.finished.fetch_add(1, std::memory_order_release);
}

void notifier_fn(Ctx& c) {
  unsigned ls = 0;
  std::uint32_t rng = 0x85ebca6bu ^ c.seed;
  if (rng == 0) rng = 1;

  for (int it = 0; it < c.iters; ++it) {
    c.pred.store(0, std::memory_order_relaxed);    // safe: previous iteration
    c.data.store(0, std::memory_order_relaxed);    // ended at the barrier
    bar(c, ls);                                    // start of iteration

    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    const unsigned dn = (static_cast<unsigned>(it) % 96u) * 3u + (rng & 31u);
    spin(dn);                                      // slide the notify around

    c.data.store(magic(it), std::memory_order_relaxed);
    c.pred.store(1, std::memory_order_release);
    if (c.nwaiters == 1) c.nf.notify_one();        // exactly ONE notify
    else                 c.nf.notify_all();

    bar(c, ls);                                    // end of iteration
  }
  c.finished.fetch_add(1, std::memory_order_release);
}

void run_scenario(int nw, int iters, int round) {
  Ctx c(nw, iters, static_cast<std::uint32_t>(round) * 2246822519u + static_cast<std::uint32_t>(nw));

  std::vector<std::thread> ts;
  ts.reserve(static_cast<size_t>(nw) + 1);
  for (int i = 0; i < nw; ++i) ts.emplace_back(waiter_fn, std::ref(c), i);
  ts.emplace_back(notifier_fn, std::ref(c));

  unsigned last = 0;
  auto lastchange = clk::now();
  while (c.finished.load(std::memory_order_acquire) < nw + 1) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));

    const size_t nwait = c.nf.num_waiters();
    if (nwait > static_cast<size_t>(nw)) {
      std::fprintf(stderr, "round %d: num_waiters()=%zu with only %d waiters\n",
                   round, nwait, nw);
      fail("internal waiter counter is corrupted (leak/underflow around "
           "prepare_wait / cancel_wait / commit_wait)");
    }

    const unsigned p = c.progress.load(std::memory_order_relaxed);
    const auto now = clk::now();
    if (p != last) { last = p; lastchange = now; }
    else if (now - lastchange > STALL_LIMIT) {
      std::fprintf(stderr,
                   "round %d: no progress for %lld ms (waiters=%d, done=%u/%d)\n",
                   round,
                   (long long)std::chrono::duration_cast<std::chrono::milliseconds>(
                     now - lastchange).count(),
                   nw, p, iters * nw);
      fail("lost wakeup: a notify issued between prepare_wait() and "
           "commit_wait() did not release the waiter (waiter blocked/spinning "
           "forever although the predicate is true)");
    }
  }

  for (auto& t : ts) t.join();

  if (c.bad.load(std::memory_order_relaxed) == 1) {
    fail("stale payload: waiter returned from the wait protocol observing the "
         "predicate but not the data published before it");
  }
  if (c.nf.num_waiters() != 0) {
    fail("waiter count not restored to zero after every waiter completed "
         "(commit_wait/cancel_wait accounting is broken)");
  }
}

} // namespace

int main() {
  const auto t0 = clk::now();

  for (int round = 1; round <= MAX_ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);

    // Scenario A: one waiter, single notify_one() aimed at the
    // prepare_wait -> commit_wait window.
    run_scenario(1, 1024, round);
    if (clk::now() - t0 > TIME_BUDGET) break;

    // Scenario B: three waiters straddling the window, single notify_all().
    run_scenario(3, 384, round);
    if (clk::now() - t0 > TIME_BUDGET) break;
  }

  return 0;
}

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
// Stress test for lost wakeups in tf::AtomicNotifier.
//
//   Phase A : all N threads are pushed into the *committed waiter* state
//             (our own counter says every thread returned from prepare_wait,
//             the notifier's own waiter count reads N, and a settle delay is
//             inserted so the threads are really parked).  A single
//             notify_all() must then wake EXACTLY N threads within a timeout.
//
//   Phase B : the documented Dekker protocol is raced: the predicate is a
//             relaxed store and all ordering must come from the fences inside
//             prepare_wait()/notify_all().  Randomized delays on both sides
//             sweep the window.  Every thread must finish (either via
//             cancel_wait or via a wakeup); a wedged thread is caught by the
//             timeout.
//
//   Phase C : notify_n(k) on fully committed waiters must wake at least k
//             waiters, and a subsequent notify_all() must release the rest.
//
// Any timeout, premature wake, wrong wake count or leaked waiter count is
// reported through fail().
// ---------------------------------------------------------------------------

#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;
using msec = std::chrono::milliseconds;

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  __asm__ __volatile__("" ::: "memory");
#endif
}

inline void spin_n(unsigned n) noexcept {
  for(unsigned i = 0; i < n; ++i) cpu_relax();
}

constexpr int MODE_COMMIT = 0;   // unconditionally become a committed waiter
constexpr int MODE_RACE   = 1;   // full predicate protocol, raced with notify
constexpr int MODE_QUIT   = 2;

struct Shared {
  tf::AtomicNotifier*   nf {nullptr};
  unsigned              N  {0};

  // generation-based barrier: main bumps `gen`, every worker runs one pass
  std::atomic<uint64_t> gen      {0};
  std::atomic<int>      mode     {MODE_COMMIT};

  // user predicate of the notifier protocol (deliberately relaxed accesses)
  std::atomic<int>      pred     {0};

  std::atomic<unsigned> prepared {0};  // returned from prepare_wait()
  std::atomic<unsigned> woke     {0};  // returned from commit_wait()
  std::atomic<unsigned> finished {0};  // completed the whole pass
};

void wait_for_gen(std::atomic<uint64_t>& gen, uint64_t target) {
  for(int i = 0; i < 512; ++i) {
    if(gen.load(std::memory_order_acquire) >= target) return;
    cpu_relax();
  }
  for(int i = 0; i < 64; ++i) {
    if(gen.load(std::memory_order_acquire) >= target) return;
    std::this_thread::yield();
  }
  uint64_t cur = gen.load(std::memory_order_acquire);
  while(cur < target) {
    gen.wait(cur, std::memory_order_acquire);      // barrier, not the notifier
    cur = gen.load(std::memory_order_acquire);
  }
}

void worker(Shared* S, unsigned idx) {

  uint64_t mygen = 0;

  for(;;) {

    ++mygen;
    wait_for_gen(S->gen, mygen);

    const int m = S->mode.load(std::memory_order_acquire);
    if(m == MODE_QUIT) return;

    if(m == MODE_COMMIT) {
      // ---- force the committed waiter state, no predicate short-circuit ----
      S->nf->prepare_wait(idx);
      S->prepared.fetch_add(1, std::memory_order_release);
      S->nf->commit_wait(idx);                    // must block until notified
      S->woke.fetch_add(1, std::memory_order_release);
    }
    else {
      // ---- canonical protocol, raced against the notifying thread ----
      const unsigned d =
        static_cast<unsigned>((mygen * 2654435761u + idx * 40503u) % 331u);
      spin_n(d);

      if(S->pred.load(std::memory_order_relaxed) == 0) {
        S->nf->prepare_wait(idx);
        if(S->pred.load(std::memory_order_relaxed) != 0) {
          S->nf->cancel_wait(idx);
        }
        else {
          S->nf->commit_wait(idx);
          S->woke.fetch_add(1, std::memory_order_release);
        }
      }
    }

    S->finished.fetch_add(1, std::memory_order_acq_rel);
  }
}

template <typename F>
bool wait_until(F&& f, msec tmo) {
  const auto t0 = clk::now();
  for(;;) {
    for(int i = 0; i < 128; ++i) {
      if(f()) return true;
      cpu_relax();
    }
    if(clk::now() - t0 > tmo) return f();
    std::this_thread::yield();
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  const unsigned N = (hw < 4u) ? 4u : ((hw > 8u) ? 8u : hw);

  // Keep the notifier on the stack of main(): if we fail() we exit() without
  // running its destructor while threads are still parked inside it.
  tf::AtomicNotifier nf(N);

  Shared S;
  S.nf = &nf;
  S.N  = N;

  std::vector<std::thread> ts;
  ts.reserve(N);
  for(unsigned i = 0; i < N; ++i) {
    ts.emplace_back(worker, &S, i);
  }

  uint64_t g = 0;
  auto start_pass = [&](int mode) {
    S.pred.store(0, std::memory_order_relaxed);
    S.prepared.store(0, std::memory_order_relaxed);
    S.woke.store(0, std::memory_order_relaxed);
    S.finished.store(0, std::memory_order_relaxed);
    S.mode.store(mode, std::memory_order_relaxed);
    ++g;
    S.gen.store(g, std::memory_order_release);
    S.gen.notify_all();
  };

  const auto  t_start   = clk::now();
  const auto  budget    = std::chrono::seconds(17);   // hard self-imposed cap
  const int   MAX_ROUND = 400;
  const int   ATTEMPTS  = 24;                         // race attempts / round
  const msec  TMO       = msec(4000);

  bool stop = false;

  for(int round = 1; round <= MAX_ROUND && !stop; ++round) {

    if(clk::now() - t_start > budget) break;

    std::fprintf(stderr, "ROUND %d\n", round);

    if(nf.num_waiters() != 0) {
      fail("notifier waiter count is not zero at the start of a round "
           "(leaked waiter from a previous phase)");
    }

    // ================= phase A: committed waiters + notify_all =============
    {
      start_pass(MODE_COMMIT);

      if(!wait_until([&]{ return S.prepared.load(std::memory_order_acquire) == N; }, TMO)) {
        std::fprintf(stderr, "  prepared=%u expected=%u\n",
                     S.prepared.load(std::memory_order_relaxed), N);
        fail("phase A: not all threads returned from prepare_wait() in time");
      }

      if(!wait_until([&]{ return nf.num_waiters() == N; }, TMO)) {
        std::fprintf(stderr, "  num_waiters=%zu expected=%u\n",
                     nf.num_waiters(), N);
        fail("phase A: notifier waiter count does not match the number of "
             "threads that called prepare_wait()");
      }

      // let every thread actually park inside commit_wait()
      std::this_thread::sleep_for(msec(1));

      if(S.woke.load(std::memory_order_acquire) != 0 ||
         S.finished.load(std::memory_order_acquire) != 0) {
        std::fprintf(stderr, "  woke=%u finished=%u\n",
                     S.woke.load(std::memory_order_relaxed),
                     S.finished.load(std::memory_order_relaxed));
        fail("phase A: a thread returned from commit_wait() before any "
             "notification was issued (broken epoch handshake)");
      }

      nf.notify_all();

      if(!wait_until([&]{ return S.finished.load(std::memory_order_acquire) == N; }, TMO)) {
        std::fprintf(stderr, "  woke=%u/%u num_waiters=%zu\n",
                     S.woke.load(std::memory_order_relaxed), N, nf.num_waiters());
        fail("phase A: LOST WAKEUP -- notify_all() did not wake all committed "
             "waiters (deadlock detected by timeout)");
      }

      const unsigned w = S.woke.load(std::memory_order_acquire);
      if(w != N) {
        std::fprintf(stderr, "  woke=%u expected=%u\n", w, N);
        fail("phase A: wrong number of threads woke up from commit_wait()");
      }

      if(nf.num_waiters() != 0) {
        std::fprintf(stderr, "  num_waiters=%zu\n", nf.num_waiters());
        fail("phase A: waiter count was not restored to zero after all "
             "waiters woke up");
      }
    }

    // ============== phase B: race prepare/commit against notify ============
    for(int a = 0; a < ATTEMPTS; ++a) {

      start_pass(MODE_RACE);

      const unsigned d =
        static_cast<unsigned>((round * 37 + a * 11) % 89) * 5u;
      spin_n(d);

      // documented usage: set the predicate, then notify.  The ordering must
      // be supplied by the fences inside the notifier itself.
      S.pred.store(1, std::memory_order_relaxed);
      nf.notify_all();

      if(!wait_until([&]{ return S.finished.load(std::memory_order_acquire) == N; }, TMO)) {
        std::fprintf(stderr, "  attempt=%d finished=%u/%u woke=%u num_waiters=%zu\n",
                     a, S.finished.load(std::memory_order_relaxed), N,
                     S.woke.load(std::memory_order_relaxed), nf.num_waiters());
        fail("phase B: LOST WAKEUP -- a thread is stuck in commit_wait() even "
             "though the predicate was set and notify_all() was called");
      }

      if(nf.num_waiters() != 0) {
        std::fprintf(stderr, "  attempt=%d num_waiters=%zu\n", a, nf.num_waiters());
        fail("phase B: waiter count is not zero after every thread finished "
             "(prepare/cancel/commit accounting is broken)");
      }

      if(clk::now() - t_start > budget) { stop = true; break; }
    }
    if(stop) break;

    // =============== phase C: notify_n on committed waiters ================
    {
      start_pass(MODE_COMMIT);

      if(!wait_until([&]{
           return S.prepared.load(std::memory_order_acquire) == N &&
                  nf.num_waiters() == N;
         }, TMO)) {
        std::fprintf(stderr, "  prepared=%u num_waiters=%zu expected=%u\n",
                     S.prepared.load(std::memory_order_relaxed),
                     nf.num_waiters(), N);
        fail("phase C: threads did not reach the committed waiter state");
      }

      std::this_thread::sleep_for(msec(1));

      if(S.woke.load(std::memory_order_acquire) != 0) {
        fail("phase C: a thread returned from commit_wait() before any "
             "notification was issued");
      }

      const unsigned k = 1u + static_cast<unsigned>(round) % (N - 1u); // 1..N-1
      nf.notify_n(k);

      if(!wait_until([&]{ return S.woke.load(std::memory_order_acquire) >= k; }, TMO)) {
        std::fprintf(stderr, "  notify_n(%u) woke=%u num_waiters=%zu\n",
                     k, S.woke.load(std::memory_order_relaxed), nf.num_waiters());
        fail("phase C: LOST WAKEUP -- notify_n() woke fewer waiters than "
             "requested (deadlock detected by timeout)");
      }

      nf.notify_all();

      if(!wait_until([&]{ return S.finished.load(std::memory_order_acquire) == N; }, TMO)) {
        std::fprintf(stderr, "  finished=%u/%u woke=%u num_waiters=%zu\n",
                     S.finished.load(std::memory_order_relaxed), N,
                     S.woke.load(std::memory_order_relaxed), nf.num_waiters());
        fail("phase C: LOST WAKEUP -- notify_all() left waiters asleep after "
             "a partial notify_n()");
      }

      const unsigned w = S.woke.load(std::memory_order_acquire);
      if(w != N) {
        std::fprintf(stderr, "  woke=%u expected=%u\n", w, N);
        fail("phase C: wrong number of threads woke up from commit_wait()");
      }

      if(nf.num_waiters() != 0) {
        fail("phase C: waiter count was not restored to zero");
      }
    }
  }

  // ------------------------------- shutdown --------------------------------
  S.mode.store(MODE_QUIT, std::memory_order_relaxed);
  ++g;
  S.gen.store(g, std::memory_order_release);
  S.gen.notify_all();

  for(auto& t : ts) {
    t.join();
  }

  if(nf.num_waiters() != 0) {
    fail("waiter count is not zero after all threads terminated");
  }

  std::fprintf(stderr, "no bug found (threads=%u)\n", N);
  return 0;
}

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

#include <algorithm>
#include <cstring>

namespace {

using clk = std::chrono::steady_clock;

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// busy-wait that the optimizer cannot remove; ~1-2ns per iteration
inline void burn(long n) noexcept {
  volatile long sink = 0;
  for(long i = 0; i < n; ++i) {
    sink = sink + 1;
  }
  (void)sink;
}

// iterations of burn() per nanosecond
double calibrate() {
  burn(500000);                                  // warm up
  auto t0 = clk::now();
  burn(4000000);
  auto t1 = clk::now();
  double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
  if(ns <= 0.0) return 1.0;
  double ipns = 4000000.0 / ns;
  if(ipns < 0.02) ipns = 0.02;
  if(ipns > 50.0) ipns = 50.0;
  return ipns;
}

struct Shared {
  alignas(64) std::atomic<unsigned> go        {0};  // attempt id handed to the waiter
  alignas(64) std::atomic<unsigned> ready     {0};  // waiter is one instruction from commit_wait
  alignas(64) std::atomic<unsigned> done      {0};  // waiter returned from commit_wait/cancel_wait
  alignas(64) std::atomic<int>      predicate {0};  // user predicate
  alignas(64) std::atomic<int>      stop      {0};
  alignas(64) std::atomic<int>      load_on   {0};
  alignas(64) std::atomic<long>     ncommit   {0};
  alignas(64) std::atomic<long>     ncancel   {0};
};

// ---------------------------------------------------------------------------
// The waiter implements exactly the documented protocol.  Because the notifier
// publishes the predicate only *after* observing `ready`, the re-check below
// virtually always fails and the thread really goes into commit_wait(), i.e.
// into the futex.  A notify issued after prepare_wait() must therefore always
// bring it back out.
// ---------------------------------------------------------------------------
void waiter_fn(tf::AtomicNotifier* ec, Shared* s) {
  unsigned attempt = 1;
  for(;;) {
    int spins = 0;
    while(s->go.load(std::memory_order_acquire) != attempt) {
      if(s->stop.load(std::memory_order_relaxed)) {
        return;
      }
      if(++spins > 8192) { spins = 0; std::this_thread::yield(); }
      else               { cpu_relax(); }
    }

    if(s->predicate.load(std::memory_order_seq_cst)) {       // fast path
      s->done.store(attempt, std::memory_order_release);
      ++attempt;
      continue;
    }

    ec->prepare_wait(0);

    if(s->predicate.load(std::memory_order_seq_cst)) {       // re-check
      ec->cancel_wait(0);
      s->ncancel.fetch_add(1, std::memory_order_relaxed);
      s->done.store(attempt, std::memory_order_release);
      ++attempt;
      continue;
    }

    // last store before entering the dangerous window; the notifier is already
    // spinning on this line, so it learns about it within ~100ns.
    s->ready.store(attempt, std::memory_order_release);

    ec->commit_wait(0);

    s->ncommit.fetch_add(1, std::memory_order_relaxed);
    s->done.store(attempt, std::memory_order_release);
    ++attempt;
  }
}

// CPU hogs used to provoke a preemption of the notifier between its futex wake
// and the epoch publication.
void load_fn(Shared* s) {
  while(!s->stop.load(std::memory_order_relaxed)) {
    if(s->load_on.load(std::memory_order_relaxed)) {
      burn(3000);
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(300));
    }
  }
}

template <typename F>
bool await(F f, int ms) {
  if(f()) return true;
  for(int i = 0; i < 2000; ++i) {
    cpu_relax();
    if(f()) return true;
  }
  const auto dl = clk::now() + std::chrono::milliseconds(ms);
  for(;;) {
    std::this_thread::yield();
    if(f()) return true;
    if(clk::now() > dl) return f();
  }
}

} // namespace

int main() {

  // heap allocated and intentionally never deleted: on a detected failure the
  // waiter may still be parked and the destructor's assertion must not fire.
  auto* ec = new tf::AtomicNotifier(4);

  Shared s;

  const double ipns         = calibrate();
  const double MAX_DELAY_NS = 14000.0;   // covers "not parked yet" .. "deeply parked"
  const int    NSTEPS       = 224;       // ~62ns resolution
  const double STEP_NS      = MAX_DELAY_NS / NSTEPS;

  std::thread waiter(waiter_fn, ec, &s);

  unsigned hc = std::thread::hardware_concurrency();
  unsigned nload = (hc >= 2) ? std::min<unsigned>(hc, 6u) : 2u;
  std::vector<std::thread> load;
  load.reserve(nload);
  for(unsigned i = 0; i < nload; ++i) {
    load.emplace_back(load_fn, &s);
  }

  const auto deadline = clk::now() + std::chrono::seconds(17);
  const int  ATTEMPTS = 500;

  unsigned a = 0;
  char msg[320];

  for(int round = 1; round <= 1000000; ++round) {

    if(clk::now() >= deadline) break;

    std::fprintf(stderr, "ROUND %d\n", round);

    const int loaded = (round % 2 == 0) ? 1 : 0;
    s.load_on.store(loaded, std::memory_order_relaxed);

    for(int k = 0; k < ATTEMPTS; ++k) {

      ++a;

      // sweep the notify offset across the whole parking path, with a per-round
      // sub-step phase shift so the resolution effectively keeps increasing.
      const int    idx = static_cast<int>((a + static_cast<unsigned>(round) * 13u)
                                          % static_cast<unsigned>(NSTEPS));
      const double dns = STEP_NS * idx + (round % 7) * (STEP_NS / 7.0);
      const long   d   = static_cast<long>(dns * ipns);

      s.predicate.store(0, std::memory_order_seq_cst);
      s.go.store(a, std::memory_order_release);

      // --- tight, maximally precise wait for the waiter to enter the window ---
      bool got = false;
      for(int i = 0; i < 200000; ++i) {
        if(s.ready.load(std::memory_order_acquire) == a) { got = true; break; }
      }
      if(!got) {
        if(!await([&]{ return s.ready.load(std::memory_order_acquire) == a; }, 300)) {
          s.load_on.store(0, std::memory_order_relaxed);    // remove scheduling noise
          if(!await([&]{ return s.ready.load(std::memory_order_acquire) == a; }, 4000)) {
            std::snprintf(msg, sizeof(msg),
              "waiter never reached the prepare_wait/commit_wait window "
              "(round %d, attempt %u)", round, a);
            fail(msg);
          }
          s.load_on.store(loaded, std::memory_order_relaxed);
        }
      }

      // notifier side of the protocol
      s.predicate.store(1, std::memory_order_seq_cst);
      burn(d);                                   // slide into the futex window
      if(a & 1u) { ec->notify_one(); }
      else       { ec->notify_n(1);  }           // same single-wake code path

      // the notify was issued strictly after prepare_wait(), so the waiter
      // must come back out.
      if(!await([&]{ return s.done.load(std::memory_order_acquire) == a; }, 200)) {
        // confirm without any CPU pressure so that a mere scheduling delay
        // cannot be mistaken for a lost wakeup
        s.load_on.store(0, std::memory_order_relaxed);
        if(!await([&]{ return s.done.load(std::memory_order_acquire) == a; }, 1500)) {
          std::snprintf(msg, sizeof(msg),
            "lost wakeup: commit_wait() never returned although notify was "
            "issued after prepare_wait() and after the predicate was set "
            "(round %d, attempt %u, notify offset %.0fns, loaded=%d, "
            "waiters=%zu)",
            round, a, dns, loaded, ec->num_waiters());
          fail(msg);
        }
        s.load_on.store(loaded, std::memory_order_relaxed);
      }

      if(clk::now() >= deadline) break;
    }
  }

  s.load_on.store(0, std::memory_order_relaxed);
  s.stop.store(1, std::memory_order_release);
  waiter.join();
  for(auto& t : load) t.join();

  std::fprintf(stderr, "attempts=%u commit_wait=%ld cancel_wait=%ld\n",
               a, s.ncommit.load(), s.ncancel.load());

  // every prepare_wait must have been matched by a commit_wait/cancel_wait
  if(ec->num_waiters() != 0) {
    fail("waiter count not restored to 0 after all waiters returned");
  }

  // notifying with no waiters must be a no-op
  ec->notify_one();
  ec->notify_all();
  ec->notify_n(ec->size());
  if(ec->num_waiters() != 0) {
    fail("notify with no waiters corrupted the waiter count");
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

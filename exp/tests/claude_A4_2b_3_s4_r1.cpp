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
// What this test checks, beyond "does it hang?":
//
//   INVARIANT 1: at any time, the number of registered waiters reported by
//                num_waiters() is <= the number of waiter slots N, because a
//                thread never has more than one outstanding prepare_wait().
//
//   INVARIANT 2: once every waiter thread has finished (each prepare_wait was
//                matched by exactly one cancel_wait or commit_wait), the
//                registered waiter count must be back to 0.  This is also what
//                ~AtomicNotifier() asserts, so a correct implementation can be
//                destroyed normally - we do destroy it here.
//
//   INVARIANT 3: no lost wakeup, and the predicate published before the
//                notification is visible once commit_wait() returns.
//
// The blocking path is forced deterministically (handshake + sleep) instead of
// relying on a lucky interleaving, and a single notifier object is reused for
// many wait/notify cycles so that any accounting leak accumulates quickly.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

inline clk::time_point dl_after(double secs) {
  return clk::now() + std::chrono::microseconds(static_cast<long long>(secs * 1e6));
}

template <typename T>
bool wait_ge(std::atomic<T>& a, T target, double secs) {
  auto dl = dl_after(secs);
  unsigned c = 0;
  while(a.load(std::memory_order_seq_cst) < target) {
    if((++c & 0x1FFu) == 0u) {
      if(clk::now() > dl) return false;
      std::this_thread::yield();
    }
  }
  return true;
}

inline void busy(unsigned n) {
  volatile unsigned x = 0;
  for(unsigned i = 0; i < n; ++i) x = x + 1u;
}

[[noreturn]] void fail_fmt(const char* fmt, long long a, long long b) {
  static thread_local char buf[320];
  std::snprintf(buf, sizeof(buf), fmt, a, b);
  fail(buf);
}

// ---------------------------------------------------------------------------
// (A) deterministic blocking path, single waiter, one notifier reused for
//     many cycles.  After every cycle the registered waiter count must be 0.
// ---------------------------------------------------------------------------
void scenario_handshake(int round, int cycles) {

  tf::AtomicNotifier nt(1);

  if(nt.num_waiters() != 0) {
    fail("AtomicNotifier: a freshly constructed notifier reports a non-zero "
         "num_waiters()");
  }

  for(int c = 0; c < cycles; ++c) {

    std::atomic<int> pred{0}, armed{0}, done{0};

    std::thread w([&]{
      if(pred.load(std::memory_order_seq_cst) == 0) {
        nt.prepare_wait(0);
        if(pred.load(std::memory_order_seq_cst) != 0) {
          nt.cancel_wait(0);                 // cannot happen here: see below
        }
        else {
          armed.store(1, std::memory_order_seq_cst);
          nt.commit_wait(0);                 // guaranteed to block for a while
        }
      }
      // The predicate was published (seq_cst) before the notification, and
      // commit_wait() must establish the corresponding ordering, so the store
      // has to be visible here.  Allow a generous grace period anyway.
      if(!wait_ge(pred, 1, 2.0)) {
        fail("AtomicNotifier: commit_wait() returned but the predicate stored "
             "before notify_one() is still not visible to the woken waiter");
      }
      done.store(1, std::memory_order_seq_cst);
    });

    // The main thread does not touch 'pred' until 'armed' is set, so the
    // waiter must go down the blocking path.
    if(!wait_ge(armed, 1, 5.0)) {
      fail("AtomicNotifier: the waiter never reached commit_wait() "
           "(prepare_wait appears to be stuck)");
    }

    // Give the waiter time to actually park inside commit_wait().
    std::this_thread::sleep_for(std::chrono::milliseconds(2));

    // INVARIANT 1 with exactly one blocked waiter.
    {
      size_t nw = nt.num_waiters();
      if(nw != 1) {
        fail_fmt("AtomicNotifier: exactly one waiter is registered and blocked, "
                 "but num_waiters() reports %lld (cycle %lld) - the internal "
                 "waiter count is corrupted",
                 (long long)nw, (long long)c);
      }
    }

    pred.store(1, std::memory_order_seq_cst);
    nt.notify_one();

    if(!wait_ge(done, 1, 5.0)) {
      fail("AtomicNotifier: lost wakeup - commit_wait() did not return after "
           "notify_one() was issued with the waiter already parked");
    }
    w.join();

    // INVARIANT 2: the wait is over, nothing may remain registered.
    {
      size_t nw = nt.num_waiters();
      if(nw != 0) {
        fail_fmt("AtomicNotifier: after commit_wait() returned and the waiter "
                 "thread exited, num_waiters() is %lld instead of 0 (cycle "
                 "%lld) - commit_wait() does not unregister the waiter",
                 (long long)nw, (long long)c);
      }
    }
  }
  (void)round;
  // nt is destroyed here: ~AtomicNotifier() asserts the waiter count is 0.
}

// ---------------------------------------------------------------------------
// (B) N waiters, K notify rounds through the canonical protocol, with the
//     notification slid across the prepare/commit window.  Checks the waiter
//     count invariants continuously plus liveness.
// ---------------------------------------------------------------------------
void scenario_stress(int round, int N, int K, int mode) {

  tf::AtomicNotifier nt(static_cast<size_t>(N));

  std::atomic<long long> pred{0}, arrived{0};
  std::atomic<int>       finished{0};

  std::vector<std::thread> ts;
  ts.reserve(static_cast<size_t>(N));

  for(int i = 0; i < N; ++i) {
    ts.emplace_back([&, i]{
      for(long long k = 1; k <= (long long)K; ++k) {
        arrived.fetch_add(1, std::memory_order_seq_cst);
        while(pred.load(std::memory_order_seq_cst) < k) {
          nt.prepare_wait(static_cast<size_t>(i));
          if(pred.load(std::memory_order_seq_cst) >= k) {
            nt.cancel_wait(static_cast<size_t>(i));
            break;
          }
          nt.commit_wait(static_cast<size_t>(i));
        }
      }
      finished.fetch_add(1, std::memory_order_seq_cst);
    });
  }

  for(long long k = 1; k <= (long long)K; ++k) {

    // every waiter has entered iteration k (and is therefore about to block)
    if(!wait_ge(arrived, (long long)N * k, 5.0)) {
      fail("AtomicNotifier: the waiters stopped making progress - a wakeup was "
           "lost somewhere in the prepare/commit protocol");
    }

    // slide the notification across the prepare_wait/commit_wait window
    busy(static_cast<unsigned>(((round * 31 + (int)k * 17) % 64) * 8));

    pred.store(k, std::memory_order_seq_cst);

    switch(mode) {
      case 0:  nt.notify_all();                       break;
      case 1:  nt.notify_n(static_cast<size_t>(N));   break;
      default: for(int i = 0; i < N; ++i) nt.notify_one(); break;
    }

    // INVARIANT 1: never more registered waiters than waiter slots.
    size_t nw = nt.num_waiters();
    if(nw > static_cast<size_t>(N)) {
      fail_fmt("AtomicNotifier: num_waiters() reports %lld registered waiters "
               "although at most %lld threads can be waiting - waiters are "
               "never unregistered when commit_wait() returns",
               (long long)nw, (long long)N);
    }
  }

  if(!wait_ge(finished, N, 5.0)) {
    fail("AtomicNotifier: waiters remained blocked in commit_wait() although "
         "the predicate was published and the notification was issued");
  }

  for(auto& t : ts) t.join();

  // INVARIANT 2
  {
    size_t nw = nt.num_waiters();
    if(nw != 0) {
      fail_fmt("AtomicNotifier: all waiter threads have exited, every "
               "prepare_wait() was matched by a cancel_wait()/commit_wait(), "
               "yet num_waiters() is %lld instead of 0 (N=%lld)",
               (long long)nw, (long long)N);
    }
  }
  // nt is destroyed here (destructor assertion must hold).
}

} // namespace

int main() {

  const double TIME_BUDGET = 12.0;   // seconds
  const int    MAX_ROUNDS  = 300;

  const auto t0 = clk::now();
  auto elapsed = [&]{
    return std::chrono::duration<double>(clk::now() - t0).count();
  };

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    if(elapsed() > TIME_BUDGET) break;

    std::fprintf(stderr, "ROUND %d\n", r);

    // (A) deterministic park/wake cycles on a *reused* notifier
    scenario_handshake(r, 2);

    // (B) multi-waiter stress with all three notification flavours
    scenario_stress(r, 1, 24, r % 3);
    scenario_stress(r, 2, 24, (r + 1) % 3);
    scenario_stress(r, 4, 24, (r + 2) % 3);
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

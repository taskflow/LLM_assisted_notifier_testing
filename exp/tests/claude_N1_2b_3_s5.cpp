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
// Test targeting the two-phase protocol window: prepare_wait() .. commit_wait()
//
// Invariants exercised (all must hold for a correct notifier):
//
//  1. A thread that calls prepare_wait()+commit_wait() with no notification in
//     between must actually park (it becomes a committed waiter and does not
//     return on its own).
//
//  2. A notification that is issued *after* prepare_wait() (established with a
//     seq_cst handshake, so the notifier is guaranteed to observe the
//     pre-waiter in the state word) must never be lost, no matter whether it
//     lands before, during, or after the commit_wait() transition.
//
//  3. Exact accounting: if K notifications are issued and, at the moment each
//     one is issued, at least one not-yet-released waiter is registered, then
//     K waiters must be released.  We only ever issue a notification after we
//     have observed enough arrivals, so this holds by construction.
//
//  4. After everybody is released, no waiter may remain marked as waiting and
//     the notifier state must be clean (the notifier's own destructor assert
//     also checks this since we build a fresh notifier per sub-test).
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

inline void spin_n(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    volatile unsigned x = i;
    (void)x;
  }
}

struct Rng {
  uint32_t s;
  explicit Rng(uint32_t seed) : s(seed ? seed : 0x9E3779B9u) {}
  uint32_t operator()() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }
};

// wait until counter >= target, or timeout (ms). returns false on timeout.
bool await_at_least(std::atomic<int>& c, int target, int ms) {
  auto t0 = clk::now();
  for(;;) {
    if(c.load(std::memory_order_acquire) >= target) return true;
    if(clk::now() - t0 > std::chrono::milliseconds(ms)) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

// spin (with occasional yield) until flag becomes non-zero
void spin_until(std::atomic<int>& f) {
  unsigned k = 0;
  while(f.load(std::memory_order_seq_cst) == 0) {
    if((++k & 1023u) == 0) std::this_thread::yield();
  }
}

// ---------------------------------------------------------------------------
// Sub-test A: commit_wait() must actually block when no notification happened,
// and a later notify_one() must release it.
// ---------------------------------------------------------------------------
void subtest_block_then_notify() {

  tf::NonblockingNotifier nf(1);

  std::atomic<int> in_window{0};
  std::atomic<int> done{0};

  std::thread w([&]{
    nf.prepare_wait(0);
    in_window.store(1, std::memory_order_seq_cst);   // handshake (release)
    nf.commit_wait(0);                               // must park here
    done.store(1, std::memory_order_release);
  });

  spin_until(in_window);

  // wait until the thread is a committed (parked) waiter
  bool registered = false;
  auto t0 = clk::now();
  while(clk::now() - t0 < std::chrono::seconds(3)) {
    if(done.load(std::memory_order_acquire) != 0) {
      fail("commit_wait() returned although no notification was ever issued");
    }
    if(nf.num_waiters() == 1) { registered = true; break; }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  if(!registered) {
    fail("thread never became a committed waiter after prepare_wait/commit_wait");
  }

  // dwell a little: it must stay parked
  std::this_thread::sleep_for(std::chrono::milliseconds(2));
  if(done.load(std::memory_order_acquire) != 0) {
    fail("commit_wait() woke up without any notification");
  }

  nf.notify_one();

  if(!await_at_least(done, 1, 4000)) {
    fail("lost wakeup: parked waiter not released by notify_one()");
  }
  w.join();

  if(nf.num_waiters() != 0) {
    fail("waiter still registered as waiting after having been notified");
  }
}

// ---------------------------------------------------------------------------
// Sub-test B: a single notify_one() fired *inside* the prepare_wait ->
// commit_wait window (with a scanned/randomized offset) must not be lost.
// ---------------------------------------------------------------------------
void subtest_window_race(unsigned spin_waiter, unsigned spin_notifier) {

  tf::NonblockingNotifier nf(1);

  std::atomic<int> in_window{0};
  std::atomic<int> done{0};

  std::thread w([&]{
    nf.prepare_wait(0);
    in_window.store(1, std::memory_order_seq_cst);
    spin_n(spin_waiter);            // sit inside the two-phase window
    nf.commit_wait(0);
    done.store(1, std::memory_order_release);
  });

  spin_until(in_window);            // guaranteed to see the pre-waiter below
  spin_n(spin_notifier);            // land before / during / after the commit
  nf.notify_one();

  if(!await_at_least(done, 1, 4000)) {
    fail("lost wakeup: notify_one() issued in the prepare_wait/commit_wait "
         "window did not release the waiter");
  }
  w.join();

  if(nf.num_waiters() != 0) {
    fail("waiter still registered as waiting after the window race");
  }
}

// ---------------------------------------------------------------------------
// Sub-test C: several waiters sitting in the window, notified with exact
// accounting.  mode 0: one notify_one per observed arrival
//               mode 1: single notify_all once everybody arrived
//               mode 2: two notify_n(2), each after enough arrivals
// ---------------------------------------------------------------------------
void subtest_multi(unsigned seed, int mode) {

  constexpr int T = 4;

  tf::NonblockingNotifier nf(T);

  std::atomic<int> go{0};
  std::atomic<int> arrived{0};
  std::atomic<int> finished{0};

  std::vector<std::thread> ws;
  ws.reserve(T);

  for(int i = 0; i < T; ++i) {
    ws.emplace_back([&, i]{
      Rng rng(seed + 7919u * static_cast<unsigned>(i + 1));
      while(go.load(std::memory_order_acquire) == 0) std::this_thread::yield();
      nf.prepare_wait(static_cast<size_t>(i));
      arrived.fetch_add(1, std::memory_order_seq_cst);   // handshake
      spin_n(rng() % 3000u);                             // stay in the window
      nf.commit_wait(static_cast<size_t>(i));
      finished.fetch_add(1, std::memory_order_release);
    });
  }

  std::thread nt([&]{
    Rng rng(seed * 2654435761u + 13u);
    while(go.load(std::memory_order_acquire) == 0) std::this_thread::yield();

    if(mode == 0) {
      int issued = 0;
      while(issued < T) {
        // only notify once we know at least (issued+1) waiters are registered
        if(arrived.load(std::memory_order_seq_cst) > issued) {
          spin_n(rng() % 800u);
          nf.notify_one();
          ++issued;
        }
        else {
          std::this_thread::yield();
        }
      }
    }
    else if(mode == 1) {
      while(arrived.load(std::memory_order_seq_cst) < T) std::this_thread::yield();
      spin_n(rng() % 800u);
      nf.notify_all();
    }
    else {
      while(arrived.load(std::memory_order_seq_cst) < 2) std::this_thread::yield();
      spin_n(rng() % 800u);
      nf.notify_n(2);
      while(arrived.load(std::memory_order_seq_cst) < T) std::this_thread::yield();
      spin_n(rng() % 800u);
      nf.notify_n(2);
    }
  });

  go.store(1, std::memory_order_release);

  if(!await_at_least(finished, T, 5000)) {
    if(mode == 0) {
      fail("lost wakeup: notify_one() racing with prepare_wait/commit_wait left "
           "a waiter blocked forever");
    }
    else if(mode == 1) {
      fail("lost wakeup: notify_all() racing with prepare_wait/commit_wait left "
           "a waiter blocked forever");
    }
    else {
      fail("lost wakeup: notify_n() racing with prepare_wait/commit_wait left "
           "a waiter blocked forever");
    }
  }

  nt.join();
  for(auto& t : ws) t.join();

  if(nf.num_waiters() != 0) {
    fail("waiters still registered as waiting after all of them returned");
  }
  // nf's destructor additionally asserts that the internal state is clean
}

} // namespace

int main() {

  const auto t_start = clk::now();
  const int  MAX_ROUNDS = 600;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    if(clk::now() - t_start > std::chrono::seconds(18)) {
      break;   // stay well inside the time budget
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    // (A) commit_wait must block, then be released
    subtest_block_then_notify();

    // (B) scan the prepare_wait -> commit_wait window with varying offsets
    unsigned sw = static_cast<unsigned>((r * 37) % 4001);
    unsigned sn = static_cast<unsigned>((r * 91) % 2003);
    subtest_window_race(sw, sn);
    subtest_window_race(sn, sw);
    subtest_window_race(0u, sw);          // notify as early as possible
    subtest_window_race(sw, 0u);

    // (C) multiple waiters caught inside the window
    unsigned seed = static_cast<unsigned>(r) * 2246822519u + 1u;
    subtest_multi(seed, 0);
    subtest_multi(seed + 1u, 1);
    subtest_multi(seed + 2u, 2);
  }

  return 0;
}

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

#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

inline double secs_since(const clk::time_point& t) {
  return std::chrono::duration<double>(clk::now() - t).count();
}

// spin/yield until f() is true, or the timeout expires
template <typename F>
bool spin_until(F f, double timeout_s) {
  const auto t0 = clk::now();
  for(unsigned round = 0; ; ++round) {
    for(int i = 0; i < 256; ++i) {
      if(f()) return true;
    }
    if(secs_since(t0) > timeout_s) return f();
    if(round < 512) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

inline void pause_n(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
  }
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};

constexpr uint64_t K1 = 200;   // interleavings per round in phase 1
constexpr size_t   NW = 4;     // notifier capacity

struct Ctx {
  tf::NonblockingNotifier nf{NW};

  // ---- phase 1 : single waiter, notification injected inside the window ----
  std::atomic<uint64_t> pred  {0};
  std::atomic<uint64_t> start1{0};
  std::atomic<uint64_t> win1  {0};   // waiter is inside prepare/commit window
  std::atomic<uint64_t> done1 {0};

  // ---- phase 2 : commit_wait must block when nobody notifies ----
  std::atomic<int> p2_go  {0};
  std::atomic<int> p2_pre {0};
  std::atomic<int> p2_woke{0};
  std::atomic<int> p2_done{0};

  // ---- phase 3 : two waiters inside the window at the same time ----
  std::atomic<int> p3_go   {0};
  std::atomic<int> tokens  {0};
  std::atomic<int> p3_win0 {0};
  std::atomic<int> p3_win1 {0};
  std::atomic<int> p3_done {0};
};

// ---------------------------------------------------------------------------
// phase 3 body, executed by both waiters
// tokens == number of waiters, so a correct implementation can never deadlock:
// a waiter that has not taken a token always sees tokens >= 1.
// ---------------------------------------------------------------------------
void waiter_phase3(Ctx& C, size_t wid, std::atomic<int>& winflag) {

  if(!spin_until([&]{ return C.p3_go.load() == 1; }, 15.0)) {
    fail("phase3: waiter timed out waiting for the phase to start");
  }

  unsigned long spins = 0;
  bool got = false;

  while(!got) {
    int t = C.tokens.load();
    while(t > 0) {
      if(C.tokens.compare_exchange_weak(t, t - 1)) { got = true; break; }
    }
    if(got) break;

    C.nf.prepare_wait(wid);           // ---- window opens
    winflag.store(1);
    if(C.tokens.load() > 0) { C.nf.cancel_wait(wid); continue; }
    C.nf.commit_wait(wid);            // ---- window closes

    if(++spins > 500000ul) {
      fail("phase3: commit_wait keeps returning although no notification is pending "
           "(broken pre-waiter/epoch accounting)");
    }
  }

  C.p3_done.fetch_add(1);
}

// ---------------------------------------------------------------------------
void waiterA(Ctx& C) {

  // ------------------------- phase 1 -------------------------
  for(uint64_t i = 1; i <= K1; ++i) {

    if(!spin_until([&]{ return C.start1.load() >= i; }, 5.0)) {
      fail("phase1: waiter timed out waiting for the iteration to start");
    }

    unsigned long spins = 0;
    for(;;) {
      if(C.pred.load() != 0) break;                        // predicate true -> act
      C.nf.prepare_wait(0);                                // ---- window opens
      C.win1.store(i);                                     // notifier strikes here
      if(C.pred.load() != 0) { C.nf.cancel_wait(0); break; }
      C.nf.commit_wait(0);                                 // ---- window closes
      if(++spins > 500000ul) {
        fail("phase1: commit_wait keeps returning although only one notification "
             "was issued (broken pre-waiter/epoch accounting)");
      }
    }

    C.pred.store(0);
    C.done1.store(i);
  }

  // ------------------------- phase 2 -------------------------
  if(!spin_until([&]{ return C.p2_go.load() == 1; }, 5.0)) {
    fail("phase2: waiter timed out waiting for the phase to start");
  }

  C.nf.prepare_wait(0);
  C.p2_pre.store(1);
  if(C.pred.load() != 0) {   // only possible after the notifier armed the predicate
    C.nf.cancel_wait(0);
  }
  else {
    C.nf.commit_wait(0);     // must park: no notification has been issued yet
  }
  C.p2_woke.store(1);

  {
    unsigned long spins = 0;
    while(C.pred.load() == 0) {   // honour the protocol (no-op when correct)
      C.nf.prepare_wait(0);
      if(C.pred.load() != 0) { C.nf.cancel_wait(0); break; }
      C.nf.commit_wait(0);
      if(++spins > 500000ul) {
        fail("phase2: commit_wait returns without any notification being issued");
      }
    }
  }
  C.pred.store(0);
  C.p2_done.store(1);

  // ------------------------- phase 3 -------------------------
  waiter_phase3(C, 0, C.p3_win0);
}

void waiterB(Ctx& C) {
  waiter_phase3(C, 1, C.p3_win1);
}

// ---------------------------------------------------------------------------
void run_round(unsigned r, Rng& rng) {

  Ctx C;
  std::thread ta([&]{ waiterA(C); });
  std::thread tb([&]{ waiterB(C); });

  // =================== phase 1: notify inside the window ===================
  for(uint64_t i = 1; i <= K1; ++i) {

    C.pred.store(0);
    C.start1.store(i);

    // most iterations aim precisely at the prepare_wait -> commit_wait window
    const bool aim = ((rng.next() >> 5) & 7u) != 0u;
    if(aim) {
      if(!spin_until([&]{ return C.win1.load() >= i; }, 5.0)) {
        fail("phase1: waiter never reached the prepare_wait/commit_wait window");
      }
      pause_n(static_cast<unsigned>(rng.next() % 96));  // slide inside the window
    }

    C.pred.store(1);                       // publish work ...
    switch(i % 3) {                        // ... then notify (window interleave)
      case 0:  C.nf.notify_one();  break;
      case 1:  C.nf.notify_n(1);   break;
      default: C.nf.notify_all();  break;
    }

    if(!spin_until([&]{ return C.done1.load() >= i; }, 5.0)) {
      fail("phase1: notification issued between prepare_wait and commit_wait was "
           "lost - waiter is stuck");
    }
  }

  // ========== phase 2: commit_wait must block without notification =========
  C.pred.store(0);
  C.p2_go.store(1);
  if(!spin_until([&]{ return C.p2_pre.load() == 1; }, 5.0)) {
    fail("phase2: waiter did not enter prepare_wait");
  }

  const bool became_waiter = spin_until(
    [&]{ return C.nf.num_waiters() == 1 || C.p2_woke.load() != 0; }, 3.0);

  if(C.p2_woke.load() != 0) {
    fail("phase2: commit_wait returned although no notification was ever issued");
  }
  if(!became_waiter) {
    fail("phase2: commit_wait did not register the thread as a committed waiter");
  }

  std::this_thread::sleep_for(std::chrono::milliseconds(3));
  if(C.p2_woke.load() != 0) {
    fail("phase2: commit_wait returned although no notification was ever issued");
  }
  if(C.nf.num_waiters() != 1) {
    fail("phase2: committed waiter disappeared from the waiting set");
  }

  C.pred.store(1);
  C.nf.notify_one();
  if(!spin_until([&]{ return C.p2_woke.load() == 1; }, 5.0)) {
    fail("phase2: notify_one failed to wake the parked (committed) waiter");
  }
  if(!spin_until([&]{ return C.p2_done.load() == 1; }, 5.0)) {
    fail("phase2: waiter did not resume after being notified");
  }

  // ======== phase 3: two waiters inside the window simultaneously ==========
  C.tokens.store(0);
  C.p3_go.store(1);
  if(!spin_until([&]{ return C.p3_win0.load() == 1 && C.p3_win1.load() == 1; }, 5.0)) {
    fail("phase3: waiters did not both reach the prepare_wait/commit_wait window");
  }
  pause_n(static_cast<unsigned>(rng.next() % 64));

  C.tokens.store(2);
  switch(r % 3) {
    case 0:  C.nf.notify_all(); break;
    case 1:  C.nf.notify_n(2);  break;
    default: C.nf.notify_one(); C.nf.notify_one(); break;
  }

  if(!spin_until([&]{ return C.p3_done.load() == 2; }, 5.0)) {
    fail("phase3: notification issued during the prepare_wait/commit_wait window "
         "was lost - waiter(s) stuck");
  }

  ta.join();
  tb.join();

  if(C.nf.num_waiters() != 0) {
    fail("waiters remain registered in the waiting set after the round finished");
  }
  // ~Ctx also destroys the notifier, whose own assertion verifies that the
  // pre-waiter count and the waiter stack are empty again.
}

} // namespace

int main() {

  const auto t0 = clk::now();
  const double budget     = 13.0;   // wall-clock budget for the whole run
  const unsigned max_round = 400;

  for(unsigned r = 1; r <= max_round; ++r) {
    if(secs_since(t0) > budget) break;
    std::fprintf(stderr, "ROUND %u\n", r);
    Rng rng(0x243F6A8885A308D3ull ^ (static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ull));
    run_round(r, rng);
  }

  std::fprintf(stderr, "no bug detected\n");
  return 0;
}

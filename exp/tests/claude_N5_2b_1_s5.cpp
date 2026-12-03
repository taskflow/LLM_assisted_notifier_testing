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
// Stress test for lost wakeups in tf::NonblockingNotifier
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

clk::time_point g_start;

double elapsed_s() {
  return std::chrono::duration<double>(clk::now() - g_start).count();
}

// Absolute safety valve: never run anywhere near the harness kill time.
// Reaching it means the machine was pathologically slow, not that a bug was
// found, so we exit with "no bug".
constexpr double HARD_LIMIT_S = 23.0;

void check_hard_limit() {
  if(elapsed_s() > HARD_LIMIT_S) {
    std::fprintf(stderr, "time limit reached; stopping without a verdict\n");
    std::exit(0);
  }
}

// Bounded wait for a predicate. Returns false on timeout (deadlock detector).
template <typename Pred>
bool wait_for(Pred p, double seconds) {
  const auto deadline = clk::now() +
    std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(seconds));
  unsigned spins = 0;
  for(;;) {
    if(p()) return true;
    if(clk::now() >= deadline) return p();   // one last chance
    check_hard_limit();
    if(++spins < 128) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0xD1B54A32D192ED03ull) {}
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};

constexpr double WAIT_TIMEOUT_S = 4.0;   // per-wait deadlock timeout

// ---------------------------------------------------------------------------
// Phase A: every thread is driven into the *committed* waiter state, then a
// known number of them is notified and the wakeup count is checked exactly.
// ---------------------------------------------------------------------------
void phase_exact(size_t N) {

  tf::NonblockingNotifier notifier(N);

  std::atomic<size_t> woke{0};
  std::atomic<size_t> exited{0};
  std::atomic<bool>   stop{false};

  std::vector<std::thread> ts;
  ts.reserve(N);

  for(size_t i = 0; i < N; ++i) {
    ts.emplace_back([&, i] {
      for(;;) {
        notifier.prepare_wait(i);
        if(stop.load(std::memory_order_seq_cst)) {   // predicate re-check
          notifier.cancel_wait(i);
          break;
        }
        notifier.commit_wait(i);                     // park
        woke.fetch_add(1, std::memory_order_acq_rel);
      }
      exited.fetch_add(1, std::memory_order_release);
    });
  }

  for(size_t k = 1; k <= N; ++k) {

    // (1) force ALL threads into the committed waiter state. num_waiters()
    //     only counts slots in state kWaiting, i.e. threads that have already
    //     removed themselves from the pre-wait counter, pushed themselves onto
    //     the waiter stack and are parked. So after this point the notifier
    //     state has: pre-waiters == 0, stack == N committed waiters.
    if(!wait_for([&] { return notifier.num_waiters() == N; }, WAIT_TIMEOUT_S)) {
      fail("timeout: not every thread reached the committed waiter state "
           "(a waiter never parked or an earlier wakeup was lost)");
    }

    const size_t K    = k;                                  // expected wakeups
    const size_t base = woke.load(std::memory_order_acquire);

    // (2) notify exactly K committed waiters
    if(K == N)       notifier.notify_all();
    else if(K == 1)  notifier.notify_one();
    else             notifier.notify_n(K);

    // (3) exactly K threads must wake up -- not fewer (lost wakeup) ...
    if(!wait_for([&] {
         const size_t d = woke.load(std::memory_order_acquire) - base;
         if(d > K) {
           fail("over-notification: more threads woke up than were notified");
         }
         return d == K;
       }, WAIT_TIMEOUT_S)) {
      fail("lost wakeup: fewer threads woke up than were notified "
           "(notified waiters stayed parked)");
    }

    // ... and not more (the woken threads re-park; nothing may wake them again)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if(woke.load(std::memory_order_acquire) - base != K) {
      fail("over-notification: extra threads woke up after the notification");
    }
  }

  // shutdown: keep notifying until everybody leaves, bounded by a timeout
  stop.store(true, std::memory_order_seq_cst);
  const auto deadline = clk::now() + std::chrono::duration<double>(WAIT_TIMEOUT_S);
  while(exited.load(std::memory_order_acquire) != N) {
    notifier.notify_all();
    if(clk::now() > deadline) {
      fail("timeout at shutdown: a waiter never woke up (lost wakeup)");
    }
    check_hard_limit();
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  for(auto& t : ts) t.join();
}

// ---------------------------------------------------------------------------
// Phase B: maximal park/unpark churn. Notifier threads pop waiters right while
// they are committing, hitting the window between "pushed on the waiter stack"
// and "marked as parked". A wakeup lost there strands a waiter that is no
// longer reachable from the stack, so the bounded drain below cannot free it.
// ---------------------------------------------------------------------------
void phase_race(size_t N, unsigned mode, double burst_s) {

  tf::NonblockingNotifier notifier(N);

  std::atomic<bool>   stop{false};    // tells the waiters to leave
  std::atomic<bool>   hstop{false};   // tells the helpers to leave
  std::atomic<size_t> exited{0};
  std::atomic<size_t> wakes{0};

  std::vector<std::thread> workers, helpers;
  workers.reserve(N);

  for(size_t i = 0; i < N; ++i) {
    workers.emplace_back([&, i] {
      Rng rng(i + 12345);
      while(!stop.load(std::memory_order_acquire)) {
        const uint64_t r = rng.next();
        notifier.prepare_wait(i);
        if(stop.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(i);
          break;
        }
        if((r & 15u) == 0u) {            // exercise the cancel path too
          notifier.cancel_wait(i);
        }
        else {
          notifier.commit_wait(i);
          wakes.fetch_add(1, std::memory_order_relaxed);
        }
        // small, thread specific desynchronisation
        for(unsigned s = 0, e = unsigned((r >> 8) & 63u); s < e; ++s) {
          std::atomic_signal_fence(std::memory_order_seq_cst);
        }
      }
      exited.fetch_add(1, std::memory_order_release);
    });
  }

  for(unsigned j = 0; j < 2; ++j) {
    helpers.emplace_back([&, j] {
      uint64_t c = j;
      while(!hstop.load(std::memory_order_relaxed)) {
        switch(mode) {
          case 0: notifier.notify_all(); break;
          case 1: notifier.notify_one(); break;
          default:
            switch(c & 3u) {
              case 0:  notifier.notify_one();               break;
              case 1:  notifier.notify_n(2);                break;
              case 2:  notifier.notify_all();               break;
              default: notifier.notify_n(1 + (c % N));      break;
            }
            break;
        }
        ++c;
      }
    });
  }

  // Observer: touching every waiter slot keeps those cache lines shared and
  // widens the commit->park window that a lost wakeup lives in.
  helpers.emplace_back([&] {
    volatile size_t sink = 0;
    while(!hstop.load(std::memory_order_relaxed)) {
      sink = notifier.num_waiters();
    }
    (void)sink;
  });

  std::this_thread::sleep_for(
    std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(burst_s)));

  hstop.store(true, std::memory_order_relaxed);
  for(auto& t : helpers) t.join();

  // Drain: every waiter must be reachable by a notification. If one was
  // stranded by a lost wakeup, this loop times out instead of hanging.
  stop.store(true, std::memory_order_seq_cst);
  const auto deadline = clk::now() + std::chrono::duration<double>(WAIT_TIMEOUT_S);
  while(exited.load(std::memory_order_acquire) != N) {
    notifier.notify_all();
    if(clk::now() > deadline) {
      fail("lost wakeup: a committed waiter stayed parked forever "
           "(notify_all could no longer reach it)");
    }
    check_hard_limit();
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  for(auto& t : workers) t.join();

  if(wakes.load(std::memory_order_relaxed) == 0) {
    // not a correctness bug, only a warning that the round did no work
    std::fprintf(stderr, "warning: race phase produced no wakeups\n");
  }
}

} // namespace

int main() {

  g_start = clk::now();

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;

  const size_t n_exact = 8;
  const size_t n_race  = std::max<size_t>(8, std::min<size_t>(32, size_t(2) * hw));

  // start a new round only while there is room for its worst case
  const double ROUND_BUDGET_S = 13.0;

  unsigned round = 0;
  do {
    ++round;
    std::fprintf(stderr, "ROUND %u\n", round);
    std::fflush(stderr);

    phase_exact(n_exact);
    phase_race(n_race, round % 3u, 0.05);

  } while(elapsed_s() < ROUND_BUDGET_S && round < 100000u);

  std::fprintf(stderr, "no bug found after %u rounds (%.1f s)\n", round, elapsed_s());
  return 0;
}

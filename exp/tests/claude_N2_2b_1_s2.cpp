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
// Lost-wakeup stress test for tf::NonblockingNotifier
//
// Structure of one round:
//
//   1) main opens the round; every worker thread performs
//         prepare_wait(wid); commit_wait(wid);
//      No predicate can ever be true during the entry phase, so every thread
//      is *guaranteed* to travel all the way into the committed waiter state
//      (pushed on the waiter stack, state == kWaiting, parked).
//
//   2) main busy-waits (with a timeout) until num_waiters() == N, i.e. all
//      N threads are fully committed waiters.  Only then does it notify.
//      This removes every legitimate "raced with the notification" excuse:
//      any thread that stays asleep afterwards is a genuine lost wakeup.
//
//   3) main issues one of many notification patterns (notify_one, notify_n,
//      notify_all, several concurrent notifiers, ...) whose exact wakeup
//      count is deterministic, then checks that *exactly* that many threads
//      woke up - not fewer (lost wakeup / deadlock, detected by timeout) and
//      not more (spurious wakeup / stack corruption).
//
//   4) main releases the remaining committed waiters with notify_all() and
//      waits (with a timeout) for all N threads to come back.
//
// Every wait is bounded by a timeout, and the whole test is bounded by a
// global time budget, so the program always terminates well below 25 s.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

template <typename F>
bool wait_until_true(F&& f, std::chrono::milliseconds tmo) {
  const auto t0 = clk::now();
  long spins = 0;
  for(;;) {
    if(f()) return true;
    if(clk::now() - t0 > tmo) return f();   // one last chance
    if(++spins < 8192) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
}

} // namespace

int main() {

  // ---- configuration ------------------------------------------------------
  const unsigned hw = std::thread::hardware_concurrency();
  size_t N = (hw >= 2) ? static_cast<size_t>(std::min<unsigned>(hw * 2u, 16u))
                       : static_cast<size_t>(8);
  if(N < 4) N = 4;
  if(N % 2) --N;                      // keep N even so N/2 splits exactly

  const int  MAX_ROUNDS      = 2000;
  const auto TIME_BUDGET     = std::chrono::seconds(16);
  const auto STEP_TIMEOUT    = std::chrono::milliseconds(3000);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int>    phase {0};      // round number that is open for waiting
  std::atomic<size_t> wakes {0};      // threads that returned from commit_wait
  std::atomic<bool>   quit  {false};

  // ---- worker -------------------------------------------------------------
  auto worker = [&](size_t id) {
    for(int r = 1; ; ++r) {
      // wait for main to open round r
      long spins = 0;
      while(phase.load(std::memory_order_acquire) < r) {
        if(quit.load(std::memory_order_acquire)) return;
        if(++spins < 4096) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
      if(quit.load(std::memory_order_acquire)) return;

      // Two-phase wait.  The predicate is false for the entire entry phase
      // (main only notifies once everybody is a committed waiter), so this
      // thread always becomes a fully committed, parked waiter.
      notifier.prepare_wait(id);
      notifier.commit_wait(id);

      wakes.fetch_add(1, std::memory_order_acq_rel);
    }
  };

  std::vector<std::thread> workers;
  workers.reserve(N);
  for(size_t i = 0; i < N; ++i) {
    workers.emplace_back(worker, i);
  }

  // ---- helper: several threads notify at the same instant ------------------
  auto concurrent_notify = [&](const std::vector<size_t>& counts) {
    std::atomic<bool> go {false};
    std::vector<std::thread> ns;
    ns.reserve(counts.size());
    for(size_t c : counts) {
      ns.emplace_back([&notifier, &go, c] {
        while(!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        if(c == 1) notifier.notify_one();
        else       notifier.notify_n(c);
      });
    }
    go.store(true, std::memory_order_release);
    for(auto& t : ns) t.join();
  };

  // ---- rounds -------------------------------------------------------------
  const auto tstart = clk::now();
  int completed = 0;
  uint64_t rng = 0x9E3779B97F4A7C15ull;
  char msg[256];

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    if(clk::now() - tstart > TIME_BUDGET) break;

    std::fprintf(stderr, "ROUND %d\n", round);

    if(notifier.num_waiters() != 0) {
      fail("stale committed waiters at the beginning of a round");
    }

    wakes.store(0, std::memory_order_relaxed);
    phase.store(round, std::memory_order_release);   // open the round

    // (1) force every thread into the committed waiter state
    if(!wait_until_true([&] { return notifier.num_waiters() == N; },
                        STEP_TIMEOUT)) {
      std::snprintf(msg, sizeof(msg),
        "timeout waiting for all threads to become committed waiters "
        "(num_waiters=%zu, expected %zu) - commit_wait appears stuck",
        notifier.num_waiters(), N);
      fail(msg);
    }
    if(wakes.load(std::memory_order_acquire) != 0) {
      fail("a thread returned from commit_wait before any notification");
    }

    // (2) notify with a pattern whose wakeup count is deterministic
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    size_t expect = 0;
    const char* what = "";

    switch(round % 10) {
      case 0:
        expect = 1; what = "notify_one()";
        notifier.notify_one();
        break;
      case 1:
        expect = 1; what = "notify_n(1)";
        notifier.notify_n(1);
        break;
      case 2:
        expect = 2; what = "notify_n(2)";
        notifier.notify_n(2);
        break;
      case 3:
        expect = N / 2; what = "notify_n(N/2)";
        notifier.notify_n(N / 2);
        break;
      case 4:
        expect = N - 1; what = "notify_n(N-1)";
        notifier.notify_n(N - 1);
        break;
      case 5:
        expect = N; what = "notify_all()";
        notifier.notify_all();
        break;
      case 6: {
        expect = N / 2; what = "N/2 concurrent notify_one()";
        std::vector<size_t> c(N / 2, 1);
        concurrent_notify(c);
      } break;
      case 7: {
        expect = N; what = "N concurrent notify_one()";
        std::vector<size_t> c(N, 1);
        concurrent_notify(c);
      } break;
      case 8: {
        expect = N; what = "2 concurrent notify_n(N/2)";
        std::vector<size_t> c{N / 2, N - N / 2};
        concurrent_notify(c);
      } break;
      default: {
        size_t k = 1 + static_cast<size_t>(rng % N);   // 1 .. N
        expect = k; what = "notify_n(random)";
        notifier.notify_n(k);
      } break;
    }

    // (3) exactly `expect` threads must wake up
    if(!wait_until_true(
          [&] { return wakes.load(std::memory_order_acquire) >= expect; },
          STEP_TIMEOUT)) {
      std::snprintf(msg, sizeof(msg),
        "LOST WAKEUP: %s on %zu committed waiters woke only %zu of %zu "
        "threads (still committed: %zu)",
        what, N, wakes.load(), expect, notifier.num_waiters());
      fail(msg);
    }

    // let any erroneous extra wakeup materialize
    std::this_thread::sleep_for(std::chrono::milliseconds(1));

    const size_t woke = wakes.load(std::memory_order_acquire);
    if(woke != expect) {
      std::snprintf(msg, sizeof(msg),
        "SPURIOUS WAKEUP: %s on %zu committed waiters woke %zu threads, "
        "expected %zu", what, N, woke, expect);
      fail(msg);
    }
    const size_t left = notifier.num_waiters();
    if(left != N - expect) {
      std::snprintf(msg, sizeof(msg),
        "inconsistent state: after %s num_waiters()=%zu, expected %zu",
        what, left, N - expect);
      fail(msg);
    }

    // (4) release the rest and resynchronize
    if(expect < N) {
      notifier.notify_all();
      if(!wait_until_true(
            [&] { return wakes.load(std::memory_order_acquire) >= N; },
            STEP_TIMEOUT)) {
        std::snprintf(msg, sizeof(msg),
          "LOST WAKEUP: notify_all() failed to wake the remaining committed "
          "waiters (%zu of %zu awake, still committed: %zu)",
          wakes.load(), N, notifier.num_waiters());
        fail(msg);
      }
    }
    if(wakes.load(std::memory_order_acquire) != N) {
      fail("more wakeups observed than there are waiting threads");
    }

    completed = round;
  }

  // ---- shutdown -----------------------------------------------------------
  quit.store(true, std::memory_order_release);
  for(auto& t : workers) t.join();

  std::fprintf(stderr,
    "no lost wakeup detected (%d rounds, %zu threads)\n", completed, N);

  return 0;
}

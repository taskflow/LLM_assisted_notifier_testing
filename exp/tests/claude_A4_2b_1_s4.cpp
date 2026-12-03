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
// Round structure (mode 0, the majority of rounds):
//   1. every worker calls prepare_wait(i), bumps a private counter, then goes
//      into commit_wait(i) -- i.e. it becomes a *committed* waiter;
//   2. the main thread waits until all N workers are registered (private
//      counter == N and the notifier's own waiter count >= N) and then sleeps
//      a bit so the workers are really parked inside the futex wait;
//   3. main issues exactly one notify_all();
//   4. main waits, with a timeout, for exactly N threads to come back out of
//      commit_wait(). Fewer than N (detected via the timeout) == lost wakeup.
//
// Round structure (mode 1, every 4th round): the classic Dekker race between
// "predicate = true; notify()" and "prepare_wait(); check predicate;
// commit_wait()". A correct notifier guarantees that no waiter can block
// forever here; a missing fence / missing wake makes a worker hang, which the
// timeout turns into a reported failure.
//
// On failure we call fail(), which exits the process; stuck worker threads are
// simply abandoned (they are blocked in the kernel and touch nothing).
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>
#include <cstdarg>

namespace {

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::microseconds;
using std::chrono::duration_cast;

constexpr int PREPARE_TIMEOUT_MS = 3000;  // generous: no false deadlocks
constexpr int WAKE_TIMEOUT_MS    = 3000;
constexpr int MAX_ROUNDS         = 2000;
constexpr int TIME_BUDGET_MS     = 13000; // stop launching rounds after this

int N = 4;                                 // number of waiter threads

tf::AtomicNotifier* g_notifier = nullptr;  // intentionally leaked

std::atomic<int>  g_round   {0};   // round number published to workers
std::atomic<int>  g_mode    {0};   // 0 = committed-wait test, 1 = dekker race
std::atomic<int>  g_pred    {-1};  // predicate for the dekker test
std::atomic<int>  g_prepared{0};   // workers that finished prepare_wait()
std::atomic<int>  g_woke    {0};   // workers that returned from commit_wait()
std::atomic<int>  g_done    {0};   // workers that finished the round
std::atomic<bool> g_stop    {false};

char g_msg[512];

[[noreturn]] void fail_fmt(const char* fmt, ...) {
  std::va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(g_msg, sizeof(g_msg), fmt, ap);
  va_end(ap);
  fail(g_msg);
}

// bounded wait for c >= target; returns false on timeout
bool wait_for_ge(std::atomic<int>& c, int target, int timeout_ms) {
  const auto deadline = clk::now() + milliseconds(timeout_ms);
  long spins = 0;
  for (;;) {
    if (c.load(std::memory_order_acquire) >= target) return true;
    if (clk::now() >= deadline) {
      return c.load(std::memory_order_acquire) >= target;
    }
    if (++spins < 512) std::this_thread::yield();
    else               std::this_thread::sleep_for(microseconds(200));
  }
}

void worker(int id) {
  int r = 0;
  for (;;) {
    ++r;
    // wait until the main thread publishes round r
    int cur;
    while ((cur = g_round.load(std::memory_order_acquire)) < r) {
      g_round.wait(cur, std::memory_order_acquire);
    }
    if (g_stop.load(std::memory_order_acquire)) return;

    const int mode = g_mode.load(std::memory_order_acquire);

    if (mode == 0) {
      // ---- become a fully committed waiter, then block ------------------
      g_notifier->prepare_wait(static_cast<size_t>(id));
      g_prepared.fetch_add(1, std::memory_order_acq_rel);
      g_notifier->commit_wait(static_cast<size_t>(id));
      g_woke.fetch_add(1, std::memory_order_acq_rel);
    }
    else {
      // ---- prepare/commit race against the notifying thread -------------
      const int target = r;
      if (g_pred.load(std::memory_order_seq_cst) != target) {
        g_notifier->prepare_wait(static_cast<size_t>(id));
        g_prepared.fetch_add(1, std::memory_order_acq_rel);
        if (g_pred.load(std::memory_order_seq_cst) == target) {
          g_notifier->cancel_wait(static_cast<size_t>(id));
        }
        else {
          g_notifier->commit_wait(static_cast<size_t>(id));
        }
      }
      else {
        g_prepared.fetch_add(1, std::memory_order_acq_rel);
      }
      g_woke.fetch_add(1, std::memory_order_acq_rel);
    }

    g_done.fetch_add(1, std::memory_order_release);
  }
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4u;
  N = static_cast<int>(std::min<unsigned>(std::max<unsigned>(hc, 4u), 8u));

  // Leaked on purpose: if a buggy implementation leaves a non-zero waiter
  // count behind we want to report it through fail(), not die in ~AtomicNotifier.
  g_notifier = new tf::AtomicNotifier(static_cast<size_t>(N));

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(N));
  for (int i = 0; i < N; ++i) threads.emplace_back(worker, i);

  const auto t0 = clk::now();
  int round = 0;

  for (round = 1; round <= MAX_ROUNDS; ++round) {

    if (duration_cast<milliseconds>(clk::now() - t0).count() > TIME_BUDGET_MS) {
      break;  // keep the whole run well under the time limit
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    const int mode = (round % 4 == 0) ? 1 : 0;

    g_prepared.store(0, std::memory_order_seq_cst);
    g_woke.store(0, std::memory_order_seq_cst);
    g_done.store(0, std::memory_order_seq_cst);
    g_mode.store(mode, std::memory_order_seq_cst);

    g_round.store(round, std::memory_order_release);
    g_round.notify_all();

    if (mode == 0) {

      // ---- 1. force every thread into the committed waiter state --------
      if (!wait_for_ge(g_prepared, N, PREPARE_TIMEOUT_MS)) {
        fail_fmt("round %d: only %d of %d threads reached prepare_wait() "
                 "within %d ms (threads stuck before committing)",
                 round, g_prepared.load(), N, PREPARE_TIMEOUT_MS);
      }

      // all prepare_wait() calls happen-before the counter we just observed,
      // so the notifier must already account for every one of them
      const size_t nw = g_notifier->num_waiters();
      if (nw < static_cast<size_t>(N)) {
        fail_fmt("round %d: %d threads completed prepare_wait() but the "
                 "notifier only reports %zu registered waiter(s); a notify "
                 "would skip the waiters entirely",
                 round, N, nw);
      }

      // give the waiters time to actually park inside the futex wait
      switch (round % 3) {
        case 0:  std::this_thread::sleep_for(microseconds(300)); break;
        case 1:  std::this_thread::sleep_for(milliseconds(1));   break;
        default: std::this_thread::sleep_for(milliseconds(3));   break;
      }

      const int early = g_woke.load(std::memory_order_acquire);
      if (early != 0) {
        fail_fmt("round %d: %d thread(s) returned from commit_wait() before "
                 "any notification was issued", round, early);
      }

      // ---- 2. single notification that must wake all committed waiters --
      g_notifier->notify_all();

      // ---- 3. timeout detects the deadlock caused by a lost wakeup ------
      if (!wait_for_ge(g_done, N, WAKE_TIMEOUT_MS)) {
        fail_fmt("LOST WAKEUP: round %d: after notify_all() only %d of %d "
                 "committed waiters woke up within %d ms (%d still blocked "
                 "in commit_wait())",
                 round, g_woke.load(), N, WAKE_TIMEOUT_MS,
                 N - g_woke.load());
      }

      // ---- 4. exactly the expected number of threads woke up ------------
      const int woke = g_woke.load(std::memory_order_acquire);
      if (woke != N) {
        fail_fmt("round %d: %d threads returned from commit_wait(), "
                 "expected exactly %d", round, woke, N);
      }
    }
    else {
      // ---- prepare/commit vs. notify race (Dekker part of the protocol) --
      // A correct notifier guarantees that no waiter can miss this.
      g_pred.store(round, std::memory_order_seq_cst);
      g_notifier->notify_all();

      if (!wait_for_ge(g_done, N, WAKE_TIMEOUT_MS)) {
        fail_fmt("LOST WAKEUP: round %d (predicate/notify race): only %d of "
                 "%d threads made progress within %d ms; %d thread(s) are "
                 "blocked in commit_wait() although the predicate is set and "
                 "notify_all() was called",
                 round, g_woke.load(), N, WAKE_TIMEOUT_MS,
                 N - g_woke.load());
      }

      const int woke = g_woke.load(std::memory_order_acquire);
      if (woke != N) {
        fail_fmt("round %d: %d threads completed the wait protocol, "
                 "expected exactly %d", round, woke, N);
      }
    }
  }

  // shut the workers down; everybody is guaranteed to be idle at this point
  g_stop.store(true, std::memory_order_seq_cst);
  g_round.store(round + 1, std::memory_order_release);
  g_round.notify_all();
  for (auto& t : threads) t.join();

  std::fprintf(stderr, "completed %d rounds with %d waiter threads, "
                       "no lost wakeup observed\n", round - 1, N);
  return 0;
}

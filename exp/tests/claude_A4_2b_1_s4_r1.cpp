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
// The notifier's waiter registration must be *balanced*:
//
//    prepare_wait()  registers a waiter (count += 1)
//    cancel_wait()   unregisters it     (count -= 1)
//    commit_wait()   unregisters it before returning (count -= 1)
//
// The count is what makes notify_one()/notify_all() cheap when nobody waits,
// and ~AtomicNotifier() asserts it is zero. Therefore, at any point where no
// thread is inside the wait protocol, num_waiters() must be exactly 0.
//
// Each round drives all N worker threads through one exit path of the
// protocol and then verifies, at a quiescent point, that the notifier is back
// to zero registered waiters. Lost-wakeup detection (timeouts) is kept too.
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>
#include <cstdarg>

namespace {

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::microseconds;
using std::chrono::duration_cast;

constexpr int PREPARE_TIMEOUT_MS = 3000;
constexpr int WAKE_TIMEOUT_MS    = 3000;
constexpr int MAX_ROUNDS         = 4000;
constexpr int TIME_BUDGET_MS     = 12000;

int N = 4;

tf::AtomicNotifier* g_notifier = nullptr;   // leaked on purpose (see below)

std::atomic<int>  g_round   {0};
std::atomic<int>  g_mode    {0};
std::atomic<int>  g_pred    {-1};
std::atomic<int>  g_prepared{0};
std::atomic<int>  g_woke    {0};
std::atomic<int>  g_done    {0};
std::atomic<bool> g_stop    {false};

char g_msg[768];

[[noreturn]] void fail_fmt(const char* fmt, ...) {
  std::va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(g_msg, sizeof(g_msg), fmt, ap);
  va_end(ap);
  fail(g_msg);
}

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

inline void burn(uint32_t& s, int iters) {
  for (int i = 0; i < iters; ++i) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

// modes
constexpr int MODE_COMMIT_ALL = 0;  // commit_wait woken by notify_all
constexpr int MODE_CANCEL     = 1;  // prepare_wait + cancel_wait
constexpr int MODE_DEKKER     = 2;  // predicate/notify race, either branch
constexpr int MODE_COMMIT_ONE = 3;  // commit_wait woken by notify_one storm

void worker(int id) {
  uint32_t rng = 0x9e3779b9u ^ (uint32_t)(id * 2654435761u);
  int r = 0;
  for (;;) {
    ++r;
    int cur;
    while ((cur = g_round.load(std::memory_order_acquire)) < r) {
      g_round.wait(cur, std::memory_order_acquire);
    }
    if (g_stop.load(std::memory_order_acquire)) return;

    const int mode = g_mode.load(std::memory_order_acquire);

    switch (mode) {

      case MODE_COMMIT_ALL:
      case MODE_COMMIT_ONE: {
        g_notifier->prepare_wait(static_cast<size_t>(id));
        g_prepared.fetch_add(1, std::memory_order_acq_rel);
        g_notifier->commit_wait(static_cast<size_t>(id));
        break;
      }

      case MODE_CANCEL: {
        g_notifier->prepare_wait(static_cast<size_t>(id));
        g_prepared.fetch_add(1, std::memory_order_acq_rel);
        burn(rng, (int)(rng % 64u));
        g_notifier->cancel_wait(static_cast<size_t>(id));
        break;
      }

      default: {  // MODE_DEKKER
        const int target = r;
        burn(rng, (int)(rng % 256u));     // vary the interleaving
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
        break;
      }
    }

    g_woke.fetch_add(1, std::memory_order_acq_rel);
    g_done.fetch_add(1, std::memory_order_release);   // release: publishes the
                                                      // waiter-count updates
  }
}

const char* mode_name(int m) {
  switch (m) {
    case MODE_COMMIT_ALL: return "prepare_wait + commit_wait + notify_all";
    case MODE_CANCEL:     return "prepare_wait + cancel_wait";
    case MODE_DEKKER:     return "predicate/notify race (cancel or commit)";
    default:              return "prepare_wait + commit_wait + notify_one";
  }
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4u;
  N = static_cast<int>(std::min<unsigned>(std::max<unsigned>(hc, 4u), 8u));

  // Leaked on purpose: if the implementation leaves a non-zero waiter count
  // behind we want to report it through fail(), not die inside the
  // ~AtomicNotifier() assertion.
  g_notifier = new tf::AtomicNotifier(static_cast<size_t>(N));

  if (g_notifier->num_waiters() != 0) {
    fail_fmt("a freshly constructed notifier already reports %zu waiter(s)",
             g_notifier->num_waiters());
  }

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(N));
  for (int i = 0; i < N; ++i) threads.emplace_back(worker, i);

  const auto t0 = clk::now();
  int round = 0;
  uint32_t rng = 0x12345677u;

  for (round = 1; round <= MAX_ROUNDS; ++round) {

    if (duration_cast<milliseconds>(clk::now() - t0).count() > TIME_BUDGET_MS) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    const int mode = round % 4;

    // ---- quiescent point: nobody is inside the protocol right now -------
    {
      const size_t nw = g_notifier->num_waiters();
      if (nw != 0) {
        fail_fmt("round %d: before the round starts, with no thread inside "
                 "the wait protocol, the notifier still reports %zu "
                 "registered waiter(s); prepare_wait() registrations are not "
                 "being released (unbalanced waiter count: notify_* can never "
                 "take its no-waiter fast path and ~AtomicNotifier() would "
                 "assert)", round, nw);
      }
    }

    g_prepared.store(0, std::memory_order_seq_cst);
    g_woke.store(0, std::memory_order_seq_cst);
    g_done.store(0, std::memory_order_seq_cst);
    g_mode.store(mode, std::memory_order_seq_cst);

    g_round.store(round, std::memory_order_release);
    g_round.notify_all();

    if (mode == MODE_COMMIT_ALL || mode == MODE_COMMIT_ONE) {

      if (!wait_for_ge(g_prepared, N, PREPARE_TIMEOUT_MS)) {
        fail_fmt("round %d: only %d of %d threads reached prepare_wait() "
                 "within %d ms", round, g_prepared.load(), N,
                 PREPARE_TIMEOUT_MS);
      }

      const size_t nw = g_notifier->num_waiters();
      if (nw < static_cast<size_t>(N)) {
        fail_fmt("round %d: %d threads completed prepare_wait() but the "
                 "notifier only reports %zu registered waiter(s)",
                 round, N, nw);
      }

      // sometimes let them really park in the futex, sometimes race
      switch (round % 6) {
        case 0:  break;
        case 1:  std::this_thread::yield(); break;
        case 2:  std::this_thread::sleep_for(microseconds(100)); break;
        case 3:  std::this_thread::sleep_for(microseconds(500)); break;
        case 4:  std::this_thread::sleep_for(milliseconds(1));   break;
        default: std::this_thread::sleep_for(milliseconds(2));   break;
      }

      if (mode == MODE_COMMIT_ALL) {
        const int early = g_woke.load(std::memory_order_acquire);
        if (early != 0) {
          fail_fmt("round %d: %d thread(s) returned from commit_wait() before "
                   "any notification was issued", round, early);
        }
        g_notifier->notify_all();
        if (!wait_for_ge(g_done, N, WAKE_TIMEOUT_MS)) {
          fail_fmt("LOST WAKEUP: round %d: after notify_all() only %d of %d "
                   "committed waiters woke up within %d ms",
                   round, g_woke.load(), N, WAKE_TIMEOUT_MS);
        }
      }
      else {
        // repeated notify_one() until everybody is out (bounded)
        const auto deadline = clk::now() + milliseconds(WAKE_TIMEOUT_MS);
        while (g_done.load(std::memory_order_acquire) < N &&
               clk::now() < deadline) {
          g_notifier->notify_one();
          std::this_thread::sleep_for(microseconds(50));
        }
        if (g_done.load(std::memory_order_acquire) < N) {
          fail_fmt("LOST WAKEUP: round %d: after repeated notify_one() only "
                   "%d of %d committed waiters woke up within %d ms",
                   round, g_woke.load(), N, WAKE_TIMEOUT_MS);
        }
      }
    }
    else if (mode == MODE_CANCEL) {

      if (!wait_for_ge(g_done, N, WAKE_TIMEOUT_MS)) {
        fail_fmt("round %d: only %d of %d threads finished the "
                 "prepare_wait()/cancel_wait() pair within %d ms",
                 round, g_woke.load(), N, WAKE_TIMEOUT_MS);
      }
    }
    else {  // MODE_DEKKER

      burn(rng, (int)(rng % 512u));       // jitter vs. the workers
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
    }

    const int woke = g_woke.load(std::memory_order_acquire);
    if (woke != N) {
      fail_fmt("round %d (%s): %d threads completed the wait protocol, "
               "expected exactly %d", round, mode_name(mode), woke, N);
    }

    // ---- quiescent point again: the count must be back to zero ----------
    // Every worker released its registration (inside commit_wait() or
    // cancel_wait()) before incrementing g_done, and we have observed
    // g_done == N with acquire semantics, so all those updates are visible.
    {
      const size_t nw = g_notifier->num_waiters();
      if (nw != 0) {
        fail_fmt("UNBALANCED WAITER COUNT: round %d (%s): all %d threads have "
                 "returned from the wait protocol, yet the notifier still "
                 "reports %zu registered waiter(s) (expected 0). A waiter that "
                 "leaves commit_wait() must undo its prepare_wait() "
                 "registration; otherwise the count grows without bound, "
                 "notify_* never sees the no-waiter fast path, and "
                 "~AtomicNotifier() asserts",
                 round, mode_name(mode), N, nw);
      }
    }
  }

  // shut the workers down; everybody is idle at this point
  g_stop.store(true, std::memory_order_seq_cst);
  g_round.store(round + 1, std::memory_order_release);
  g_round.notify_all();
  for (auto& t : threads) t.join();

  const size_t nw = g_notifier->num_waiters();
  if (nw != 0) {
    fail_fmt("after all %d rounds and all worker threads joined, the notifier "
             "still reports %zu registered waiter(s) (expected 0)",
             round - 1, nw);
  }

  std::fprintf(stderr, "completed %d rounds with %d waiter threads, "
                       "waiter count stayed balanced\n", round - 1, N);
  return 0;
}

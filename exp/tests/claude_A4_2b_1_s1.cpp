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
// Every round runs two independent experiments:
//
//   (A) "committed waiter" experiment
//       All NT worker threads are driven into the *committed* state
//       (prepare_wait + commit_wait, i.e. actually blocked inside the futex
//       wait) before the main thread issues a single notification.  Because no
//       epoch bump can happen before that notification, a correct
//       implementation must have woken exactly 0 threads at that point and
//       must wake exactly NT threads afterwards.  A bounded timeout turns a
//       lost wakeup (which would be an unbounded block) into a reported
//       failure instead of a hang.  Finally the notifier's own invariant
//       (num_waiters() == 0 once every waiter has returned; the destructor
//       asserts it) is verified.
//
//   (B) "racy predicate" experiment
//       The documented usage protocol (predicate + prepare/cancel/commit) is
//       hammered while the notifying thread stores the predicate at a randomly
//       varied point in time, so that the notification can land in the narrow
//       window between prepare_wait() and commit_wait().  Every worker must
//       leave the protocol loop; exactly NT of them must do so, within a
//       bounded timeout.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

constexpr int NT          = 8;      // number of waiter threads
constexpr int TIMEOUT_MS  = 2000;   // per-wait deadlock detection timeout
constexpr int MAX_ROUNDS  = 3000;
constexpr int BUDGET_SEC  = 15;     // wall clock budget for the round loop

char g_msg[256];

// Spin until v >= target or the timeout expires. Returns false on timeout.
bool wait_ge(const std::atomic<int>& v, int target, int ms, int& out) {
  const auto dl = clk::now() + std::chrono::milliseconds(ms);
  for(;;) {
    out = v.load(std::memory_order_acquire);
    if(out >= target) return true;
    if(clk::now() >= dl) return false;
    std::this_thread::yield();
  }
}

void busy(int n) {
  volatile int s = 0;
  for(int k=0; k<n; ++k) { s = s + k; }
}

// ---------------------------------------------------------------------------
// (A) all threads committed, then one notification
// ---------------------------------------------------------------------------
void round_committed(int round, int mode) {

  tf::AtomicNotifier ec(NT);

  std::atomic<int> prepared{0};
  std::atomic<int> woken{0};

  std::vector<std::thread> ts;
  ts.reserve(NT);

  for(int i=0; i<NT; ++i) {
    ts.emplace_back([&ec, &prepared, &woken, i]{
      ec.prepare_wait(static_cast<size_t>(i));
      prepared.fetch_add(1, std::memory_order_acq_rel);
      ec.commit_wait(static_cast<size_t>(i));       // must block until notified
      woken.fetch_add(1, std::memory_order_acq_rel);
    });
  }

  int got = 0;

  // 1. force every thread into the committed waiter state
  if(!wait_ge(prepared, NT, TIMEOUT_MS, got)) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %d mode %d: only %d/%d threads reached prepare_wait within %d ms",
      round, mode, got, NT, TIMEOUT_MS);
    fail(g_msg);
  }
  // give them time to actually enter the blocking wait
  std::this_thread::sleep_for(std::chrono::milliseconds(2));

  // nothing can have bumped the epoch yet -> nobody may have returned
  if(woken.load(std::memory_order_acquire) != 0) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %d mode %d: %d thread(s) returned from commit_wait before any "
      "notification was issued", round, mode,
      woken.load(std::memory_order_relaxed));
    fail(g_msg);
  }

  if(ec.num_waiters() == 0) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %d mode %d: all %d threads are committed waiters but "
      "num_waiters() == 0 (notification would be dropped)", round, mode, NT);
    fail(g_msg);
  }

  // 2. notify
  switch(mode) {
    case 0:
      ec.notify_all();
      break;
    case 1:
      ec.notify_n(static_cast<size_t>(NT));   // n >= size() -> notify_all
      break;
    default: {
      ec.notify_one();
      // notify_one on a non-empty waiter set must wake at least one thread
      if(!wait_ge(woken, 1, TIMEOUT_MS, got)) {
        std::snprintf(g_msg, sizeof(g_msg),
          "round %d mode %d: notify_one() woke none of the %d committed "
          "waiters within %d ms (lost wakeup)", round, mode, NT, TIMEOUT_MS);
        fail(g_msg);
      }
      ec.notify_all();                        // release the remaining ones
      break;
    }
  }

  // 3. exactly NT threads must wake up, within the timeout
  if(!wait_ge(woken, NT, TIMEOUT_MS, got)) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %d mode %d: only %d/%d threads woke up within %d ms after "
      "notification (lost wakeup)", round, mode, got, NT, TIMEOUT_MS);
    fail(g_msg);
  }

  for(auto& t : ts) t.join();

  const int w = woken.load(std::memory_order_acquire);
  if(w != NT) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %d mode %d: %d threads woke up, expected exactly %d",
      round, mode, w, NT);
    fail(g_msg);
  }

  // 4. the notifier must be back to a clean state (destructor asserts this)
  if(ec.num_waiters() != 0) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %d mode %d: num_waiters() == %zu after every waiter returned "
      "(waiter count not released; stale waiters make later notifications "
      "unreliable)", round, mode, ec.num_waiters());
    fail(g_msg);
  }
}

// ---------------------------------------------------------------------------
// (B) documented predicate protocol, notification racing with commit_wait
// ---------------------------------------------------------------------------
void round_racy(int round) {

  tf::AtomicNotifier ec(NT);

  std::atomic<int>  ready{0};
  std::atomic<int>  exited{0};
  std::atomic<bool> start{false};
  std::atomic<bool> predicate{false};

  std::vector<std::thread> ts;
  ts.reserve(NT);

  const unsigned seed = static_cast<unsigned>(round) * 2654435761u;

  for(int i=0; i<NT; ++i) {
    ts.emplace_back([&ec, &ready, &exited, &start, &predicate, i, seed]{
      ready.fetch_add(1, std::memory_order_acq_rel);
      while(!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      busy(static_cast<int>((seed >> (i & 7)) % 977) * (i + 1));

      for(;;) {
        if(predicate.load(std::memory_order_acquire)) break;
        ec.prepare_wait(static_cast<size_t>(i));
        if(predicate.load(std::memory_order_acquire)) {
          ec.cancel_wait(static_cast<size_t>(i));
          break;
        }
        ec.commit_wait(static_cast<size_t>(i));
      }
      exited.fetch_add(1, std::memory_order_acq_rel);
    });
  }

  int got = 0;

  if(!wait_ge(ready, NT, TIMEOUT_MS, got)) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %d (racy): only %d/%d threads started within %d ms",
      round, got, NT, TIMEOUT_MS);
    fail(g_msg);
  }

  start.store(true, std::memory_order_release);

  // vary where the notification lands relative to prepare_wait/commit_wait
  if((round & 3) == 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(seed % 500));
  }
  else {
    busy(static_cast<int>(seed % 20000));
  }

  // no thread may leave the loop before the predicate becomes true
  if(exited.load(std::memory_order_acquire) != 0) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %d (racy): %d thread(s) left the wait protocol while the "
      "predicate was still false", round,
      exited.load(std::memory_order_relaxed));
    fail(g_msg);
  }

  predicate.store(true, std::memory_order_seq_cst);
  ec.notify_all();

  if(!wait_ge(exited, NT, TIMEOUT_MS, got)) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %d (racy): only %d/%d threads observed the predicate within "
      "%d ms (lost wakeup: notification raced with commit_wait)",
      round, got, NT, TIMEOUT_MS);
    fail(g_msg);
  }

  for(auto& t : ts) t.join();

  const int e = exited.load(std::memory_order_acquire);
  if(e != NT) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %d (racy): %d threads finished, expected exactly %d",
      round, e, NT);
    fail(g_msg);
  }

  if(ec.num_waiters() != 0) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %d (racy): num_waiters() == %zu after all threads finished "
      "(waiter count not released)", round, ec.num_waiters());
    fail(g_msg);
  }
}

} // namespace

int main() {

  const auto t0 = clk::now();
  int round = 0;

  while(round < MAX_ROUNDS &&
        clk::now() - t0 < std::chrono::seconds(BUDGET_SEC)) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    round_committed(round, round % 3);
    round_racy(round);
  }

  std::fprintf(stderr, "no bug found after %d rounds\n", round);
  return 0;
}

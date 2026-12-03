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
// The test below targets the two-phase wait protocol of tf::AtomicNotifier:
//
//   prepare_wait(w)      // publishes "I am a waiter" + snapshots the epoch
//   ... predicate check ...
//   commit_wait(w)       // blocks until the epoch snapshot becomes stale
//
// A notify() that is issued *after* prepare_wait but *before* commit_wait must
// still wake the waiter: the notifier must observe the waiter count published
// by prepare_wait, bump the epoch, and commit_wait must notice that its
// snapshot is stale and return without blocking.
//
// Three phases are exercised per round:
//   A) notify strictly inside the prepare_wait/commit_wait window
//      (a "gap" variant makes the notify provably precede commit_wait)
//   B) notify inside the window, waiter then takes the cancel_wait path
//      (checks the bookkeeping is not corrupted; phase A is replayed after)
//   C) commit_wait must *not* return before any notification is issued
//      (catches implementations that simply do not wait)
//
// Every phase is deterministic: handshakes with acquire/release flags
// guarantee that the notifier is ordered after prepare_wait, so a correct
// implementation is always required to wake the waiters.
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static clk::time_point g_start;
static int             g_round = -1;

[[noreturn]] static void fail_round(const char* why) {
  std::fprintf(stderr, "(failure in ROUND %d)\n", g_round);
  fail(why);
}

// poll until c >= target, or timeout; returns false on timeout
static bool poll_until(std::atomic<int>& c, int target, int timeout_ms) {
  const auto t0 = clk::now();
  for (;;) {
    if (c.load(std::memory_order_acquire) >= target) return true;
    if (clk::now() - t0 > std::chrono::milliseconds(timeout_ms)) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

// ---------------------------------------------------------------------------
// Phase A: the notify lands between prepare_wait and commit_wait.
// kind: 0 = notify_one (only used with a single waiter), 1 = notify_all,
//       2 = notify_n(K)
// ---------------------------------------------------------------------------
static void phase_wake_in_window(tf::AtomicNotifier& ec, size_t K,
                                 bool gap, int kind) {
  std::atomic<int> prepared{0};
  std::atomic<int> done{0};
  std::atomic<int> predicate{0};

  std::vector<std::thread> th;
  th.reserve(K);

  for (size_t i = 0; i < K; ++i) {
    th.emplace_back([&, i] {
      // typical usage: check predicate first
      if (predicate.load(std::memory_order_acquire)) {
        done.fetch_add(1, std::memory_order_release);
        return;
      }
      ec.prepare_wait(i);
      // the main thread only sets the predicate after all waiters have
      // published 'prepared', so this check must observe 'false'
      if (predicate.load(std::memory_order_acquire)) {
        ec.cancel_wait(i);
        done.fetch_add(1, std::memory_order_release);
        return;
      }
      // -> we are now inside the prepare_wait/commit_wait window
      prepared.fetch_add(1, std::memory_order_release);
      if (gap) {
        // widen the window so the notify provably happens before commit_wait
        std::this_thread::sleep_for(std::chrono::microseconds(500));
      }
      ec.commit_wait(i);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  if (!poll_until(prepared, static_cast<int>(K), 5000)) {
    fail_round("waiters never reached the prepare_wait/commit_wait window");
  }

  // The acquire read of 'prepared' above is ordered after every waiter's
  // prepare_wait, so the notifier is required to see the waiter count.
  predicate.store(1, std::memory_order_release);
  switch (kind) {
    case 0:  ec.notify_one();  break;
    case 1:  ec.notify_all();  break;
    default: ec.notify_n(K);   break;
  }

  if (!poll_until(done, static_cast<int>(K), 3000)) {
    std::fprintf(stderr, "K=%zu gap=%d kind=%d\n", K, (int)gap, kind);
    fail_round("lost wakeup: a notify issued between prepare_wait and "
               "commit_wait did not release the waiter(s)");
  }

  for (auto& t : th) t.join();

  if (ec.num_waiters() != 0) {
    fail_round("waiter count was not restored to zero after commit_wait");
  }
}

// ---------------------------------------------------------------------------
// Phase B: the notify lands inside the window, but the waiter observes the
// predicate and cancels the wait instead of committing to it.
// ---------------------------------------------------------------------------
static void phase_cancel_in_window(tf::AtomicNotifier& ec, size_t K) {
  std::atomic<int> prepared{0};
  std::atomic<int> done{0};
  std::atomic<int> predicate{0};
  std::atomic<int> go{0};
  std::atomic<int> bad{0};

  std::vector<std::thread> th;
  th.reserve(K);

  for (size_t i = 0; i < K; ++i) {
    th.emplace_back([&, i] {
      ec.prepare_wait(i);
      prepared.fetch_add(1, std::memory_order_release);
      // stay inside the window until the main thread has notified
      while (go.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
      }
      if (predicate.load(std::memory_order_acquire) == 0) {
        // impossible: predicate was stored before the release store to 'go'
        bad.store(1, std::memory_order_relaxed);
      }
      ec.cancel_wait(i);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  if (!poll_until(prepared, static_cast<int>(K), 5000)) {
    fail_round("waiters never reached the prepare_wait/commit_wait window");
  }

  predicate.store(1, std::memory_order_release);
  ec.notify_all();
  go.store(1, std::memory_order_release);

  if (!poll_until(done, static_cast<int>(K), 3000)) {
    fail_round("cancel_wait path did not complete after a notify issued "
               "inside the prepare_wait/commit_wait window");
  }

  for (auto& t : th) t.join();

  if (bad.load(std::memory_order_relaxed) != 0) {
    fail_round("predicate published before notify was not visible to waiter");
  }
  if (ec.num_waiters() != 0) {
    fail_round("waiter count was not restored to zero after cancel_wait");
  }
}

// ---------------------------------------------------------------------------
// Phase C: commit_wait must block until the epoch is bumped by a notify.
// ---------------------------------------------------------------------------
static void phase_must_block(tf::AtomicNotifier& ec, size_t K) {
  std::atomic<int> prepared{0};
  std::atomic<int> done{0};
  std::atomic<int> predicate{0};

  std::vector<std::thread> th;
  th.reserve(K);

  for (size_t i = 0; i < K; ++i) {
    th.emplace_back([&, i] {
      ec.prepare_wait(i);
      if (predicate.load(std::memory_order_acquire)) {   // always false here
        ec.cancel_wait(i);
        done.fetch_add(1, std::memory_order_release);
        return;
      }
      prepared.fetch_add(1, std::memory_order_release);
      ec.commit_wait(i);
      done.fetch_add(1, std::memory_order_release);
    });
  }

  if (!poll_until(prepared, static_cast<int>(K), 5000)) {
    fail_round("waiters never reached the prepare_wait/commit_wait window");
  }

  // no notification is issued: every waiter must still be blocked
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  if (done.load(std::memory_order_acquire) != 0) {
    fail_round("commit_wait returned although no notification was issued");
  }

  predicate.store(1, std::memory_order_release);
  ec.notify_all();

  if (!poll_until(done, static_cast<int>(K), 3000)) {
    fail_round("commit_wait did not return after notify_all");
  }

  for (auto& t : th) t.join();

  if (ec.num_waiters() != 0) {
    fail_round("waiter count was not restored to zero after commit_wait");
  }
}

int main() {
  g_start = clk::now();

  const int MAX_ROUNDS = 400;

  for (int r = 0; r < MAX_ROUNDS; ++r) {
    if (clk::now() - g_start > std::chrono::seconds(18)) {
      break;                              // stay well below the time limit
    }
    g_round = r;
    std::fprintf(stderr, "ROUND %d\n", r);

    const size_t K   = 1 + static_cast<size_t>(r % 4);
    const bool   gap = ((r / 4) % 2) == 0;
    const int    kind = (K == 1) ? (r % 3) : (1 + (r % 2));

    tf::AtomicNotifier ec(K);

    // notify strictly inside the prepare_wait/commit_wait window
    phase_wake_in_window(ec, K, gap, kind);

    // notify inside the window followed by cancel_wait
    phase_cancel_in_window(ec, K);

    // replay the window test on the same notifier (epoch bookkeeping reuse)
    phase_wake_in_window(ec, K, !gap, kind);

    // occasionally verify commit_wait really blocks without a notification
    if (r % 10 == 0) {
      phase_must_block(ec, K);
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

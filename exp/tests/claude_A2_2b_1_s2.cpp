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
// Every round drives all N worker threads through the documented protocol
//
//     prepare_wait(i);
//     if (predicate) { cancel_wait(i); ... }
//     else           { commit_wait(i);      }
//
// The main thread does NOT notify until it has observed that
//   (a) every worker has passed the predicate check (committed counter), and
//   (b) the notifier itself reports num_waiters() == N,
// i.e. all threads are in the committed waiter state.  Only then is the
// predicate published and the notification issued.  Because the predicate is
// only set *after* every worker already took the commit_wait() branch, no
// worker can escape through cancel_wait(), so the number of threads that must
// wake up is exactly N.
//
// Every blocking step is bounded by a timeout, so a lost wakeup shows up as a
// timeout instead of a hang.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

struct Shared {
  tf::AtomicNotifier* nf {nullptr};
  unsigned N {0};
  std::atomic<uint64_t> step {0};      // published by main to start a step
  std::atomic<bool>     stop {false};
  std::atomic<bool>     pred {false};  // the user predicate
  std::atomic<bool>     notified {false};
  std::atomic<unsigned> committed {0}; // threads that entered commit_wait()
  std::atomic<unsigned> woken {0};     // threads returned from commit_wait()
  std::atomic<unsigned> escaped {0};   // threads that took cancel_wait()
  std::atomic<unsigned> early {0};     // returned before any notification
  std::atomic<unsigned> done {0};      // threads finished the step
};

char g_msg[512];

template <typename F>
bool spin_until(F&& f, int ms) {
  auto t0 = clk::now();
  int spins = 0;
  while (!f()) {
    if (clk::now() - t0 > std::chrono::milliseconds(ms)) {
      return f();
    }
    if (++spins < 128) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  return true;
}

void worker(Shared* S, unsigned tid) {
  uint64_t seen = 0;
  for (;;) {
    // wait for the next step (bounded, purely as a safety net)
    auto t0 = clk::now();
    int spins = 0;
    for (;;) {
      if (S->stop.load(std::memory_order_acquire)) return;
      uint64_t s = S->step.load(std::memory_order_acquire);
      if (s > seen) { seen = s; break; }
      if (clk::now() - t0 > std::chrono::seconds(25)) return;
      if (++spins < 256) std::this_thread::yield();
      else std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    // the documented wait protocol
    S->nf->prepare_wait(tid);
    if (S->pred.load(std::memory_order_seq_cst)) {
      S->nf->cancel_wait(tid);
      S->escaped.fetch_add(1, std::memory_order_relaxed);
    }
    else {
      S->committed.fetch_add(1, std::memory_order_release);
      S->nf->commit_wait(tid);
      // fence/fence synchronization with the notifying thread
      std::atomic_thread_fence(std::memory_order_seq_cst);
      if (!S->notified.load(std::memory_order_relaxed)) {
        S->early.fetch_add(1, std::memory_order_relaxed);
      }
      S->woken.fetch_add(1, std::memory_order_release);
    }
    S->done.fetch_add(1, std::memory_order_release);
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  unsigned N  = hw ? hw : 4u;
  if (N < 4) N = 4;
  if (N > 8) N = 8;

  // heap allocated on purpose: fail() calls exit() while workers may still be
  // blocked inside the notifier, so nothing here must be destroyed early.
  Shared* S = new Shared();
  S->N  = N;
  S->nf = new tf::AtomicNotifier(N);

  std::vector<std::thread> ths;
  ths.reserve(N);
  for (unsigned i = 0; i < N; ++i) {
    ths.emplace_back(worker, S, i);
  }

  const int  TIMEOUT_MS = 3000;             // deadlock detector
  const auto start      = clk::now();
  const auto budget     = std::chrono::seconds(14);
  const int  MAX_ROUNDS = 3000;

  auto begin_step = [&]() {
    S->committed.store(0, std::memory_order_relaxed);
    S->woken.store(0, std::memory_order_relaxed);
    S->escaped.store(0, std::memory_order_relaxed);
    S->early.store(0, std::memory_order_relaxed);
    S->done.store(0, std::memory_order_relaxed);
    S->pred.store(false, std::memory_order_relaxed);
    S->notified.store(false, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    S->step.fetch_add(1, std::memory_order_release);
  };

  // requirement 1: everyone must be a committed waiter before we notify
  auto gather = [&](int round, const char* phase) {
    if (!spin_until([&]{ return S->committed.load(std::memory_order_acquire) == N; },
                    TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d phase %s: only %u/%u threads reached commit_wait() within %d ms",
        round, phase, S->committed.load(), N, TIMEOUT_MS);
      fail(g_msg);
    }
    if (!spin_until([&]{ return S->nf->num_waiters() == N; }, TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d phase %s: %u threads committed but num_waiters()==%zu "
        "(waiter accounting is broken)",
        round, phase, N, S->nf->num_waiters());
      fail(g_msg);
    }
  };

  auto settle = [&](int round) {
    switch (round % 3) {
      case 0:  break;                                                   // race
      case 1:  std::this_thread::sleep_for(std::chrono::microseconds(100)); break;
      default: std::this_thread::sleep_for(std::chrono::milliseconds(1)); break;
    }
  };

  // requirement 3: exactly N threads must have woken up
  auto finish = [&](int round, const char* phase) {
    if (!spin_until([&]{ return S->woken.load(std::memory_order_acquire) == N; },
                    TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "lost wakeup: round %d phase %s: only %u of %u committed waiters woke "
        "within %d ms (num_waiters()=%zu)",
        round, phase, S->woken.load(), N, TIMEOUT_MS, S->nf->num_waiters());
      fail(g_msg);
    }
    if (!spin_until([&]{ return S->done.load(std::memory_order_acquire) == N; }, 1000)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d phase %s: only %u/%u threads completed the step",
        round, phase, S->done.load(), N);
      fail(g_msg);
    }
    if (S->escaped.load() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d phase %s: %u thread(s) took cancel_wait() although the "
        "predicate was false at the time of the check",
        round, phase, S->escaped.load());
      fail(g_msg);
    }
    if (S->early.load() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d phase %s: %u thread(s) returned from commit_wait() before "
        "any notification was issued",
        round, phase, S->early.load());
      fail(g_msg);
    }
    if (S->nf->num_waiters() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d phase %s: all %u waiters woke but num_waiters()==%zu",
        round, phase, N, S->nf->num_waiters());
      fail(g_msg);
    }
  };

  int round = 0;
  while (round < MAX_ROUNDS && (clk::now() - start) < budget) {
    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    // ---------------- phase A: notify_all() must wake exactly N -------------
    begin_step();
    gather(round, "A(notify_all)");
    settle(round);
    S->pred.store(true, std::memory_order_seq_cst);
    S->notified.store(true, std::memory_order_seq_cst);
    S->nf->notify_all();
    finish(round, "A(notify_all)");

    // ---------------- phase B: single notification, then release all --------
    begin_step();
    gather(round, "B(notify_one)");
    settle(round);
    S->pred.store(true, std::memory_order_seq_cst);
    S->notified.store(true, std::memory_order_seq_cst);
    if (round & 1) {
      S->nf->notify_one();
    }
    else {
      S->nf->notify_n(1 + (unsigned(round) % N));
    }
    if (!spin_until([&]{ return S->woken.load(std::memory_order_acquire) >= 1u; },
                    TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "lost wakeup: round %d phase B: no waiter woke within %d ms after a "
        "single notification (num_waiters()=%zu, committed=%u)",
        round, TIMEOUT_MS, S->nf->num_waiters(), S->committed.load());
      fail(g_msg);
    }
    S->nf->notify_all();   // release whoever is left
    finish(round, "B(notify_one+notify_all)");
  }

  S->stop.store(true, std::memory_order_release);
  for (auto& t : ths) {
    t.join();
  }

  if (S->nf->num_waiters() != 0) {
    std::snprintf(g_msg, sizeof(g_msg),
      "teardown: num_waiters()==%zu, expected 0", S->nf->num_waiters());
    fail(g_msg);
  }

  delete S->nf;
  S->nf = nullptr;
  std::fprintf(stderr, "OK: completed %d rounds with %u threads\n", round, N);
  delete S;
  return 0;
}

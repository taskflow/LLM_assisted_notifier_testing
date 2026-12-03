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
// Lost-wakeup stress test for tf::AtomicNotifier.
//
// Per round:
//   1. every waiter thread executes prepare_wait() and reports "committed",
//      main waits until all of them did and then sleeps a bit so that each
//      waiter is really parked inside commit_wait() (kernel futex wait);
//   2. main (and/or helper threads) issue notifications;
//   3. main waits, with a timeout, for exactly the expected number of waiters
//      to return from commit_wait().  A lost wakeup shows up as a waiter that
//      never returns -> the timeout fires -> fail().
//
// Why "exactly N" is the correct expectation:
//   The notifier keeps a global epoch.  A waiter leaves commit_wait() as soon
//   as the epoch differs from the one it recorded in prepare_wait().  All N
//   waiters record the same epoch (they all prepared before any notify), and
//   we issue N notify_one() calls (or one notify_all()), i.e. at least as many
//   wakeups as there are parked waiters, and each wakeup is consumed by a
//   distinct parked waiter.  Hence all N must return.  Fewer than N returning
//   means a wakeup was delivered before the epoch was published and was
//   therefore swallowed by a re-parking waiter.
// ---------------------------------------------------------------------------

#include <algorithm>

namespace {

using clk = std::chrono::steady_clock;

// ---- shared test state ----------------------------------------------------
std::atomic<int>  g_worker_round{0};   // round id the waiters should run
std::atomic<int>  g_notify_round{0};   // round id the notifier helpers act on
std::atomic<int>  g_committed{0};      // waiters that finished prepare_wait()
std::atomic<int>  g_woke{0};           // waiters that returned from commit_wait()
std::atomic<int>  g_early{0};          // waiters that woke before any notify
std::atomic<int>  g_notified{0};       // 1 once main is about to notify
std::atomic<int>  g_budget{0};         // number of notify_one() calls to share
std::atomic<int>  g_ndone{0};          // notifier helpers done for this round
std::atomic<bool> g_stop{false};

int NW = 8;                            // number of waiter threads
constexpr int NH = 3;                  // number of notifier helper threads

// ---- helpers --------------------------------------------------------------
template <typename F>
bool wait_until_true(F f, clk::duration timeout) {
  const auto t0 = clk::now();
  for (int i = 0;; ++i) {
    if (f()) return true;
    if (clk::now() - t0 > timeout) return f();
    if ((i & 63) == 63) std::this_thread::sleep_for(std::chrono::microseconds(50));
    else                std::this_thread::yield();
  }
}

// ---- waiter thread --------------------------------------------------------
void worker_main(tf::AtomicNotifier* nf, size_t id) {
  for (int r = 1;; ++r) {
    for (;;) {
      if (g_worker_round.load(std::memory_order_acquire) == r) break;
      if (g_stop.load(std::memory_order_acquire)) return;
      std::this_thread::yield();
    }

    nf->prepare_wait(id);
    g_committed.fetch_add(1);            // seq_cst: "I am a counted waiter"
    nf->commit_wait(id);                 // must block until a notify arrives
    std::atomic_thread_fence(std::memory_order_seq_cst);

    if (g_notified.load() == 0) g_early.fetch_add(1);
    g_woke.fetch_add(1);
  }
}

// ---- notifier helper thread ----------------------------------------------
void notifier_main(tf::AtomicNotifier* nf) {
  for (int r = 1;; ++r) {
    for (;;) {
      if (g_notify_round.load(std::memory_order_acquire) == r) break;
      if (g_stop.load(std::memory_order_acquire)) return;
      std::this_thread::yield();
    }
    while (g_budget.fetch_sub(1) > 0) nf->notify_one();
    g_ndone.fetch_add(1);
  }
}

// ---- cpu load thread ------------------------------------------------------
// Keeps the machine oversubscribed so that a futex wake has a real chance of
// preempting the notifying thread right after the wake and before the state
// update -- exactly the window in which a wakeup can be lost.
void spinner_main() {
  volatile unsigned x = 12345u;
  while (!g_stop.load(std::memory_order_relaxed)) {
    for (int i = 0; i < 4096; ++i) x = x * 1664525u + 1013904223u;
    std::this_thread::yield();
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;

  NW = static_cast<int>(std::min(16u, std::max(4u, hw)));
  const int NS = static_cast<int>(std::min(12u, std::max(2u, hw)));

  // heap allocated and intentionally never destroyed on the failure path, so
  // that exiting while a thread is stuck in commit_wait() cannot trip the
  // notifier's own destructor assertion.
  tf::AtomicNotifier* nf = new tf::AtomicNotifier(static_cast<size_t>(NW));

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(NW + NH + NS));
  for (int i = 0; i < NW; ++i) threads.emplace_back(worker_main, nf, static_cast<size_t>(i));
  for (int i = 0; i < NH; ++i) threads.emplace_back(notifier_main, nf);
  for (int i = 0; i < NS; ++i) threads.emplace_back(spinner_main);

  const auto t_start   = clk::now();
  const auto RUN_LIMIT = std::chrono::seconds(13);   // stop starting rounds
  const auto TO        = std::chrono::seconds(5);    // per-wait deadlock timeout

  int round = 0;
  while (round < 200000 && clk::now() - t_start < RUN_LIMIT) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    const int mode = round % 4;   // 0: notify_all, 1: N x notify_one (main),
                                  // 2: N x notify_one (concurrent), 3: notify_n

    g_committed.store(0);
    g_woke.store(0);
    g_early.store(0);
    g_notified.store(0);
    g_ndone.store(0);
    g_budget.store(mode == 2 ? NW : 0);

    // (1) drive every waiter into the committed waiter state -----------------
    g_worker_round.store(round, std::memory_order_release);

    if (!wait_until_true([&]{ return g_committed.load() == NW; }, TO)) {
      std::fprintf(stderr, "  committed=%d expected=%d\n", g_committed.load(), NW);
      fail("waiters never reached the committed-wait state (round start deadlock)");
    }

    // give each waiter time to actually park inside commit_wait()
    std::this_thread::sleep_for(std::chrono::microseconds(300));

    if (nf->num_waiters() < static_cast<size_t>(NW))
      fail("notifier waiter count is smaller than the number of committed waiters");
    if (g_woke.load() != 0)
      fail("a waiter returned from commit_wait before any notification was issued");

    // (2) notify -------------------------------------------------------------
    g_notified.store(1);
    g_notify_round.store(round, std::memory_order_release);   // release helpers

    int first_expect = NW;
    switch (mode) {
      case 0:
        nf->notify_all();
        break;
      case 1:
        for (int i = 0; i < NW; ++i) nf->notify_one();
        break;
      case 2:
        while (g_budget.fetch_sub(1) > 0) nf->notify_one();   // shared with helpers
        break;
      default:
        first_expect = NW / 2;
        nf->notify_n(static_cast<size_t>(NW / 2));
        break;
    }

    // (3) exactly the expected number of threads must wake up ----------------
    if (!wait_until_true([&]{ return g_woke.load() >= first_expect; }, TO)) {
      std::fprintf(stderr, "  mode=%d woke=%d expected at least %d\n",
                   mode, g_woke.load(), first_expect);
      fail("lost wakeup: fewer waiters woke up than notifications were issued");
    }

    if (mode == 3) nf->notify_all();   // release the remaining waiters

    if (!wait_until_true([&]{ return g_woke.load() >= NW; }, TO)) {
      std::fprintf(stderr, "  mode=%d woke=%d expected=%d still_waiting=%zu\n",
                   mode, g_woke.load(), NW, nf->num_waiters());
      fail("lost wakeup: some committed waiters were never woken (deadlock)");
    }

    if (!wait_until_true([&]{ return g_ndone.load() == NH; }, TO))
      fail("notifier helper threads did not finish their notifications");

    if (g_woke.load() != NW)
      fail("more threads woke up than expected");
    if (g_early.load() != 0)
      fail("a waiter returned from commit_wait without any matching notification");
    if (nf->num_waiters() != 0) {
      std::fprintf(stderr, "  leftover waiters=%zu\n", nf->num_waiters());
      fail("notifier waiter count did not return to zero after all waiters woke");
    }
  }

  g_stop.store(true, std::memory_order_release);
  for (auto& t : threads) t.join();

  if (nf->num_waiters() != 0)
    fail("notifier waiter count is non-zero at shutdown");

  std::fprintf(stderr, "completed %d rounds with %d waiters, no lost wakeup detected\n",
               round, NW);

  delete nf;   // only on the clean path: state is guaranteed quiescent here
  return 0;
}

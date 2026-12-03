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
//  Lost-wakeup hunt for tf::AtomicNotifier::notify_one().
//
//  The dangerous window is between the futex wake issued by
//  _state.notify_one() and the CAS that publishes the new epoch.  It is only
//  a few instructions wide, so a random preemption almost never lands in it.
//
//  Trick used here: a signal that becomes pending while the target thread is
//  executing a syscall is delivered on the return-to-user path, i.e. exactly
//  after the futex-wake syscall completes.  A signaller thread therefore
//  bombards every notifying thread with SIGUSR1; the handler busy-spins for
//  ~30us.  Whenever a signal happens to arrive during the wake syscall, the
//  notifier is frozen for 30us right in the critical window, which gives a
//  woken waiter all the time it needs to observe the (still unchanged) epoch
//  and park again -- swallowing the wake.
//
//  Per round each cell parks exactly K waiters at the same epoch and performs
//  exactly K notify_one() calls, so a correct notifier must release all K.
//  A verdict is only issued if, seconds later, the notifier still counts
//  waiters inside commit_wait() (so it is a real park, not scheduler
//  starvation) and an extra notify_all() releases them.
// ---------------------------------------------------------------------------

#include <pthread.h>
#include <signal.h>
#include <cstring>
#include <algorithm>

using clk = std::chrono::steady_clock;

static constexpr int K = 2;                  // parked waiters / notify_one calls per round per cell

static std::atomic<bool> g_stop{false};      // stops waiters + drivers
static std::atomic<bool> g_sig_stop{false};  // stops the signaller (must stop first)
static std::atomic<int>  g_round{0};
static std::atomic<long> g_handler_iters{1000};
static std::atomic<long> g_gap_iters{1000};

static void spin_iters(long n) {
  volatile unsigned x = 1u;
  for (long i = 0; i < n; ++i) { x = x * 1664525u + 1013904223u; }
}

// async-signal-safe: only a volatile-local spin and a relaxed atomic load
static void sig_handler(int) {
  spin_iters(g_handler_iters.load(std::memory_order_relaxed));
}

static long calib_iters(long target_ns) {
  const long probe = 200000;
  double best = 1e30;
  for (int k = 0; k < 5; ++k) {
    auto t0 = clk::now();
    spin_iters(probe);
    auto t1 = clk::now();
    double ns = (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
    if (ns > 0.0 && ns < best) best = ns;
  }
  if (best > 1e29) return 2000;
  double per = best / (double)probe;
  if (per < 1e-3) per = 1e-3;
  double it = (double)target_ns / per;
  if (it < 50.0)   it = 50.0;
  if (it > 2.0e7)  it = 2.0e7;
  return (long)it;
}

struct Cell {
  tf::AtomicNotifier* nf;
  std::atomic<int> committed{0};
  std::atomic<int> woke{0};
  std::atomic<int> notified{0};
  std::atomic<int> early{0};
  std::atomic<int> drv_done{0};
  std::atomic<int> badcount{0};
  std::atomic<int> seen_waiters{0};
  pthread_t        tid{};
  std::atomic<int> tid_ready{0};
  Cell() : nf(new tf::AtomicNotifier((size_t)K)) {}   // intentionally never destroyed
};

static std::vector<Cell*> g_cells;

template <typename F>
static bool wait_for(F f, clk::duration to) {
  const auto t0 = clk::now();
  for (long i = 0;; ++i) {
    if (f()) return true;
    if (clk::now() - t0 > to) return f();
    if ((i & 15) == 15) std::this_thread::sleep_for(std::chrono::microseconds(50));
    else                std::this_thread::yield();
  }
}

// ---- waiter ---------------------------------------------------------------
static void waiter_main(Cell* c, size_t id) {
  for (int r = 1;; ++r) {
    for (;;) {
      if (g_round.load(std::memory_order_acquire) == r) break;
      if (g_stop.load(std::memory_order_acquire)) return;
      std::this_thread::yield();
    }
    c->nf->prepare_wait(id);
    c->committed.fetch_add(1);          // seq_cst: "I am a counted waiter"
    c->nf->commit_wait(id);             // must block until a notification arrives
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (c->notified.load() == 0) c->early.fetch_add(1);
    c->woke.fetch_add(1);
  }
}

// ---- driver (the notifying thread; this one receives the signals) ---------
static void driver_main(Cell* c) {
  c->tid = pthread_self();
  c->tid_ready.store(1, std::memory_order_release);
  for (int r = 1;; ++r) {
    for (;;) {
      if (g_round.load(std::memory_order_acquire) == r) break;
      if (g_stop.load(std::memory_order_acquire)) return;
      std::this_thread::yield();
    }
    while (c->committed.load(std::memory_order_acquire) != K) {
      if (g_stop.load(std::memory_order_acquire)) return;
      std::this_thread::yield();
    }
    // give every waiter time to really park inside commit_wait()
    std::this_thread::sleep_for(std::chrono::microseconds(200));

    const size_t nw = c->nf->num_waiters();
    if (nw != (size_t)K) {
      c->seen_waiters.store((int)nw);
      c->badcount.store(1);
    }

    c->notified.store(1);                 // seq_cst, before any notification
    for (int i = 0; i < K; ++i) c->nf->notify_one();
    c->drv_done.store(1, std::memory_order_release);
  }
}

// ---- signaller ------------------------------------------------------------
static void signaller_main() {
  size_t i = 0;
  const size_t n = g_cells.size();
  while (!g_sig_stop.load(std::memory_order_relaxed)) {
    Cell* c = g_cells[i++ % n];
    if (c->tid_ready.load(std::memory_order_acquire)) {
      pthread_kill(c->tid, SIGUSR1);
    }
    spin_iters(g_gap_iters.load(std::memory_order_relaxed));
  }
}

int main() {

  struct sigaction sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.sa_handler = &sig_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = SA_RESTART;          // keep nanosleep/futex semantics intact
  if (::sigaction(SIGUSR1, &sa, nullptr) != 0) {
    std::fprintf(stderr, "warning: cannot install SIGUSR1 handler\n");
  }

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  const int C = (int)std::min(4u, std::max(1u, hw / 3u));   // independent notifier cells

  g_handler_iters.store(calib_iters(30000));                       // ~30us stall in the handler
  g_gap_iters.store(calib_iters(std::max(5000L, 50000L / C)));     // ~50us per driver

  for (int i = 0; i < C; ++i) g_cells.push_back(new Cell());

  std::vector<std::thread> th;
  th.reserve((size_t)C * (K + 1));
  for (auto c : g_cells) {
    for (int k = 0; k < K; ++k) th.emplace_back(waiter_main, c, (size_t)k);
    th.emplace_back(driver_main, c);
  }
  std::thread sig_thread(signaller_main);

  const auto t_start = clk::now();
  int  round = 0;
  bool bail  = false;

  while (clk::now() - t_start < std::chrono::seconds(13)) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    for (auto c : g_cells) {
      c->committed.store(0); c->woke.store(0);  c->notified.store(0);
      c->early.store(0);     c->drv_done.store(0);
      c->badcount.store(0);  c->seen_waiters.store(0);
    }
    g_round.store(round, std::memory_order_release);

    auto committed_all = [&] {
      for (auto c : g_cells) if (c->committed.load() != K) return false;
      return true;
    };
    if (!wait_for(committed_all, std::chrono::seconds(4))) {
      fail("waiters never reached the committed-wait state (prepare_wait must not block)");
    }

    auto done_all = [&] {
      for (auto c : g_cells)
        if (c->drv_done.load() != 1 || c->woke.load() != K) return false;
      return true;
    };

    if (!wait_for(done_all, std::chrono::seconds(1))) {
      // suspicious: rule out plain scheduler starvation first
      if (!wait_for(done_all, std::chrono::seconds(2))) {

        Cell* stuck = nullptr;
        for (auto c : g_cells) {
          if (c->drv_done.load() == 1 && c->woke.load() != K &&
              c->nf->num_waiters() > 0) { stuck = c; break; }
        }

        if (stuck) {
          std::fprintf(stderr,
            "  round %d: only %d of %d waiters woke; notifier still counts %zu waiter(s) "
            "inside commit_wait() although %d notify_one() calls were issued\n",
            round, stuck->woke.load(), K, stuck->nf->num_waiters(), K);

          stuck->nf->notify_all();                      // rescue the parked waiter(s)
          const bool rescued =
            wait_for([&]{ return stuck->woke.load() == K; }, std::chrono::seconds(1));

          if (rescued) {
            fail("lost wakeup: a parked waiter stayed asleep although one notify_one() per "
                 "parked waiter was issued (it only woke up after an extra notify_all())");
          }
          fail("lost wakeup: a parked waiter was never woken, not even by notify_all()");
        }

        // nothing is parked -> the threads are merely starved; allow more time
        if (!wait_for(done_all, std::chrono::seconds(2))) {
          std::fprintf(stderr,
            "WARNING: round %d did not finish but no waiter is parked; stopping without verdict\n",
            round);
          bail = true;
          break;
        }
      }
    }

    for (auto c : g_cells) {
      if (c->early.load() != 0)
        fail("a waiter returned from commit_wait without any matching notification");
      if (c->badcount.load() != 0) {
        std::fprintf(stderr, "  observed waiter count=%d expected=%d\n",
                     c->seen_waiters.load(), K);
        fail("notifier waiter count does not match the number of committed waiters");
      }
      if (c->woke.load() != K)
        fail("unexpected number of woken waiters");
      if (c->nf->num_waiters() != 0)
        fail("notifier waiter count did not return to zero after all waiters woke");
    }
  }

  // stop the signaller before any signalled thread can disappear
  g_sig_stop.store(true, std::memory_order_release);
  sig_thread.join();

  if (bail) {
    std::fprintf(stderr, "stopped after %d rounds without a verdict\n", round);
    std::fflush(nullptr);
    std::_Exit(0);
  }

  g_stop.store(true, std::memory_order_release);
  for (auto& t : th) t.join();

  for (auto c : g_cells)
    if (c->nf->num_waiters() != 0)
      fail("notifier waiter count is non-zero at shutdown");

  std::fprintf(stderr, "completed %d rounds (%d cells, %d waiters each), no lost wakeup detected\n",
               round, C, K);
  return 0;
}

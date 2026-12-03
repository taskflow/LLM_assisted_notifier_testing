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

#include <algorithm>
#include <cstdint>

using namespace std::chrono;

static const steady_clock::time_point TEST_START = steady_clock::now();

static double elapsed_s() {
  return duration<double>(steady_clock::now() - TEST_START).count();
}

// spin/sleep until f() becomes true, or the timeout expires
template <typename F>
static bool wait_until_true(F f, double timeout_s) {
  const steady_clock::time_point deadline =
    steady_clock::now() +
    duration_cast<steady_clock::duration>(duration<double>(timeout_s));
  int spins = 0;
  while (!f()) {
    if (steady_clock::now() > deadline) {
      return false;
    }
    if (++spins < 128) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(microseconds(200));
    }
  }
  return true;
}

struct Shared {
  tf::NonblockingNotifier notifier;
  std::atomic<uint64_t>   gen{0};    // round generation, drives the workers
  std::atomic<int>        stop{0};
  std::atomic<int>        pred{0};   // user-level wait predicate
  std::atomic<int>        woke{0};   // threads that returned from the wait
  explicit Shared(size_t n) : notifier(n) {}
};

static void worker(Shared* s, size_t wid) {
  uint64_t local = 0;
  for (;;) {
    // wait for the next round
    uint64_t g = s->gen.load(std::memory_order_acquire);
    while (g == local) {
      s->gen.wait(g, std::memory_order_acquire);
      g = s->gen.load(std::memory_order_acquire);
    }
    local = g;

    if (s->stop.load(std::memory_order_acquire)) {
      return;
    }

    // small deterministic stagger so that waiters commit in varying orders
    const unsigned pause = static_cast<unsigned>((local * 7u + wid * 13u) % 11u);
    for (unsigned i = 0; i < pause; ++i) {
      std::this_thread::yield();
    }

    // the documented two-phase wait protocol
    s->notifier.prepare_wait(wid);
    if (s->pred.load(std::memory_order_seq_cst)) {
      s->notifier.cancel_wait(wid);
    }
    else {
      s->notifier.commit_wait(wid);
    }
    s->woke.fetch_add(1, std::memory_order_release);
  }
}

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  const size_t N = std::min<size_t>(16, std::max<size_t>(4, hw));  // N >= 4

  Shared s(N);

  std::vector<std::thread> threads;
  threads.reserve(N);
  for (size_t i = 0; i < N; ++i) {
    threads.emplace_back(worker, &s, i);
  }

  const double TIME_BUDGET = 15.0;   // head room below the 25s limit
  const int    MAX_ROUNDS  = 4000;
  const double WAIT_TMO    = 2.0;    // per-wait deadlock/lost-wakeup timeout
  static char  msg[320];

  int round = 0;
  for (; round < MAX_ROUNDS && elapsed_s() < TIME_BUDGET; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    s.woke.store(0, std::memory_order_relaxed);
    s.pred.store(0, std::memory_order_seq_cst);

    // release the workers into this round
    s.gen.fetch_add(1, std::memory_order_release);
    s.gen.notify_all();

    // ---- (1) force every thread into the committed waiter state -----------
    if (!wait_until_true([&] { return s.notifier.num_waiters() == N; }, WAIT_TMO)) {
      std::snprintf(msg, sizeof(msg),
        "timeout: only %zu of %zu threads reached the committed waiter state",
        s.notifier.num_waiters(), N);
      fail(msg);
    }

    if (s.woke.load(std::memory_order_acquire) != 0) {
      fail("a thread returned from commit_wait() before any notification was issued");
    }

    // ---- (2) partial notification -----------------------------------------
    // Pick 1 <= k <= N-1 so that notify_n() does NOT short-circuit into
    // notify_all().  Mostly k >= 2, which is the interesting case: there are
    // no pre-waiters left, so notify_n() must pop k waiters off the committed
    // waiter stack.
    size_t k;
    if (round % 7 == 6) {
      k = 1;
    }
    else {
      k = 2 + static_cast<size_t>(round) % (N - 2);   // 2 <= k <= N-1
    }

    s.pred.store(1, std::memory_order_seq_cst);
    s.notifier.notify_n(k);

    // notify_n(k) with k committed waiters must wake exactly k of them.
    if (!wait_until_true([&] {
          return static_cast<size_t>(s.woke.load(std::memory_order_acquire)) >= k;
        }, WAIT_TMO)) {
      std::snprintf(msg, sizeof(msg),
        "lost wakeup: notify_n(%zu) woke only %d of %zu committed waiters "
        "(%zu still parked, round %d)",
        k, s.woke.load(), k, s.notifier.num_waiters(), round);
      fail(msg);
    }

    std::this_thread::sleep_for(milliseconds(3));   // let over-wakeups surface

    {
      const size_t w = static_cast<size_t>(s.woke.load(std::memory_order_acquire));
      if (w != k) {
        std::snprintf(msg, sizeof(msg),
          "notify_n(%zu) woke the wrong number of waiters: expected %zu, got %zu "
          "(round %d)", k, k, w, round);
        fail(msg);
      }
      const size_t left = s.notifier.num_waiters();
      if (left != N - k) {
        std::snprintf(msg, sizeof(msg),
          "inconsistent state after notify_n(%zu): %zu waiters registered, "
          "expected %zu (round %d)", k, left, N - k, round);
        fail(msg);
      }
    }

    // ---- (3) release the remainder ----------------------------------------
    s.notifier.notify_all();

    if (!wait_until_true([&] {
          return s.woke.load(std::memory_order_acquire) == static_cast<int>(N);
        }, WAIT_TMO)) {
      std::snprintf(msg, sizeof(msg),
        "lost wakeup: only %d of %zu threads woke up after notify_all() "
        "(%zu still parked, round %d, k=%zu)",
        s.woke.load(), N, s.notifier.num_waiters(), round, k);
      fail(msg);
    }

    if (!wait_until_true([&] { return s.notifier.num_waiters() == 0; }, WAIT_TMO)) {
      std::snprintf(msg, sizeof(msg),
        "inconsistent state: %zu waiters still registered after all threads woke up",
        s.notifier.num_waiters());
      fail(msg);
    }

    const int w = s.woke.load(std::memory_order_acquire);
    if (w != static_cast<int>(N)) {
      std::snprintf(msg, sizeof(msg),
        "unexpected wakeup count: expected %zu, got %d", N, w);
      fail(msg);
    }
  }

  // ---- shutdown -----------------------------------------------------------
  s.stop.store(1, std::memory_order_release);
  s.gen.fetch_add(1, std::memory_order_release);
  s.gen.notify_all();
  for (auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "completed %d rounds with %zu threads in %.2fs, no bug found\n",
               round, N, elapsed_s());
  return 0;
}

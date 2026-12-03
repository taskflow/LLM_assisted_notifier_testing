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
// test below
// ---------------------------------------------------------------------------

#include <mutex>
#include <condition_variable>
#include <cstdint>

namespace {

using Clock = std::chrono::steady_clock;

constexpr unsigned K            = 8;     // number of waiter threads / notifier size
constexpr int      PHASEB_ITERS = 1000;  // producer iterations per stress round
constexpr auto     BUDGET       = std::chrono::seconds(12);

static volatile unsigned g_sink = 0;     // keeps the calibrated spin alive

struct Shared {
  tf::NonblockingNotifier* nf = nullptr;

  // round control (independent of the notifier under test)
  std::mutex              mtx;
  std::condition_variable cv_start;
  std::condition_variable cv_done;
  uint64_t                round   = 0;
  int                     mode    = 0;
  unsigned                arrived = 0;
  bool                    quit    = false;

  // phase A
  std::atomic<unsigned> woken{0};

  // phase B
  std::atomic<long long> items{0};
  std::atomic<long long> consumed{0};
  std::atomic<bool>      stopB{false};
  std::atomic<unsigned>  exitedB{0};
};

Shared* S = nullptr;

// --- phase A worker: park unconditionally, count the wake-up -----------------
void phaseA_worker(unsigned id) {
  S->nf->prepare_wait(id);
  // predicate is false for the whole phase: this thread must park
  S->nf->commit_wait(id);
  S->woken.fetch_add(1, std::memory_order_release);
}

// --- phase B worker: textbook consumer using the documented protocol --------
void phaseB_worker(unsigned id) {
  auto nf = S->nf;
  for (;;) {
    // drain everything that is available
    long long v = S->items.load(std::memory_order_seq_cst);
    while (v > 0) {
      if (S->items.compare_exchange_weak(v, v - 1,
                                         std::memory_order_seq_cst,
                                         std::memory_order_seq_cst)) {
        S->consumed.fetch_add(1, std::memory_order_seq_cst);
        v = S->items.load(std::memory_order_seq_cst);
      }
    }
    if (S->stopB.load(std::memory_order_seq_cst)) break;

    nf->prepare_wait(id);
    if (S->items.load(std::memory_order_seq_cst) > 0 ||
        S->stopB.load(std::memory_order_seq_cst)) {
      nf->cancel_wait(id);
      continue;
    }
    nf->commit_wait(id);
  }
  S->exitedB.fetch_add(1, std::memory_order_seq_cst);
}

void worker_main(unsigned id) {
  uint64_t myround = 0;
  for (;;) {
    int mode;
    {
      std::unique_lock<std::mutex> lk(S->mtx);
      S->cv_start.wait(lk, [&]{ return S->quit || S->round != myround; });
      if (S->quit) return;
      myround = S->round;
      mode    = S->mode;
    }
    if (mode == 0) phaseA_worker(id);
    else           phaseB_worker(id);
    {
      std::lock_guard<std::mutex> lk(S->mtx);
      if (++S->arrived == K) S->cv_done.notify_one();
    }
  }
}

// --- phase A driver ---------------------------------------------------------
void run_phaseA(uint64_t r) {
  auto nf = S->nf;

  // wait until every thread is a *committed* waiter (stack full, no prewaiters)
  auto dl = Clock::now() + std::chrono::seconds(4);
  while (nf->num_waiters() != static_cast<size_t>(K)) {
    if (Clock::now() > dl) {
      fail("threads failed to become committed waiters within 4s");
    }
    std::this_thread::yield();
  }

  const unsigned M = 2u + static_cast<unsigned>((r / 2) % (K - 2));  // 2..K-1

  nf->notify_n(M);

  auto dl2 = Clock::now() + std::chrono::seconds(2);
  for (;;) {
    unsigned w = S->woken.load(std::memory_order_acquire);
    if (w >= M) break;
    if (Clock::now() > dl2) {
      static char buf[256];
      std::snprintf(buf, sizeof(buf),
        "lost wakeup: notify_n(%u) on %u quiesced parked waiters woke only %u of them",
        M, K, w);
      fail(buf);
    }
    std::this_thread::yield();
  }

  // release the remaining parked waiters exactly once
  nf->notify_all();
}

// --- phase B driver ---------------------------------------------------------
void run_phaseB(uint64_t r) {
  auto nf = S->nf;

  uint64_t rng = 0x9E3779B97F4A7C15ull ^ (r * 0xBF58476D1CE4E5B9ull);
  if (rng == 0) rng = 0x12345678ull;

  long long produced = 0;
  for (int i = 0; i < PHASEB_ITERS; ++i) {
    S->items.fetch_add(2, std::memory_order_seq_cst);
    produced += 2;
    nf->notify_n(2);

    // jitter the race window
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    unsigned d = static_cast<unsigned>(rng % 96u);
    if (d < 4u) {
      std::this_thread::yield();
    } else {
      for (unsigned k = 0; k < d; ++k) g_sink = g_sink + 1;
    }
  }

  // no further notifications: a correct notifier must not have lost any wakeup
  auto dl = Clock::now() + std::chrono::seconds(3);
  for (;;) {
    long long c = S->consumed.load(std::memory_order_seq_cst);
    if (c >= produced) break;
    if (Clock::now() > dl) {
      static char buf[256];
      std::snprintf(buf, sizeof(buf),
        "lost wakeup: %lld of %lld items still unconsumed after 3s "
        "(consumers parked while work is available; parked=%zu)",
        produced - c, produced, S->nf->num_waiters());
      fail(buf);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }

  // shutdown: keep notifying so that shutdown itself cannot false-positive
  S->stopB.store(true, std::memory_order_seq_cst);
  auto dl2 = Clock::now() + std::chrono::seconds(4);
  while (S->exitedB.load(std::memory_order_seq_cst) < K) {
    nf->notify_all();
    if (Clock::now() > dl2) {
      fail("consumers remained parked after repeated notify_all() (lost wakeup)");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
}

} // namespace

int main() {

  S = new Shared();                                  // intentionally leaked
  S->nf = new tf::NonblockingNotifier(K);            // intentionally leaked

  std::vector<std::thread> ws;
  ws.reserve(K);
  for (unsigned i = 0; i < K; ++i) ws.emplace_back(worker_main, i);

  const auto t0 = Clock::now();
  uint64_t r = 0;

  while (Clock::now() - t0 < BUDGET && r < 100000) {
    ++r;
    std::fprintf(stderr, "ROUND %llu\n", static_cast<unsigned long long>(r));

    const int mode = (r % 2 == 1) ? 0 : 1;   // odd: deterministic, even: stress

    S->woken.store(0, std::memory_order_relaxed);
    S->items.store(0, std::memory_order_relaxed);
    S->consumed.store(0, std::memory_order_relaxed);
    S->exitedB.store(0, std::memory_order_relaxed);
    S->stopB.store(false, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    {
      std::lock_guard<std::mutex> lk(S->mtx);
      S->arrived = 0;
      S->mode    = mode;
      S->round   = r;
    }
    S->cv_start.notify_all();

    if (mode == 0) run_phaseA(r);
    else           run_phaseB(r);

    {
      std::unique_lock<std::mutex> lk(S->mtx);
      if (!S->cv_done.wait_for(lk, std::chrono::seconds(4),
                               [&]{ return S->arrived == K; })) {
        fail("threads did not return from the notifier after being notified "
             "(lost wakeup)");
      }
    }
  }

  {
    std::lock_guard<std::mutex> lk(S->mtx);
    S->quit = true;
  }
  S->cv_start.notify_all();
  for (auto& t : ws) t.join();

  std::fprintf(stderr, "completed %llu rounds without detecting a bug\n",
               static_cast<unsigned long long>(r));
  return 0;
}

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
// Test below
// ---------------------------------------------------------------------------
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline void spin_n(unsigned n) {
  for (unsigned i = 0; i < n; ++i) cpu_relax();
}

inline uint64_t xs(uint64_t& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17;
  return s;
}

constexpr int  SPIN_BUDGET       = 4096;
constexpr auto NOTIFY_TIMEOUT    = std::chrono::seconds(4);
constexpr auto STALL_TIMEOUT     = std::chrono::seconds(8);
constexpr auto SHUTDOWN_TIMEOUT  = std::chrono::seconds(5);

struct Shared {
  std::atomic<int>      tokens    {0};   // the user predicate (work items)
  std::atomic<uint64_t> win       {0};   // odd == a waiter is inside the window
  std::atomic<uint64_t> ack       {0};   // handshake back to the waiter
  std::atomic<int>      in_window {0};   // # of waiters inside the window
  std::atomic<uint64_t> consumed  {0};
  std::atomic<uint64_t> beat      {0};   // global heartbeat (progress detector)
  std::atomic<int>      alive     {0};
  std::atomic<bool>     stop      {false};
  std::atomic<bool>     done      {false};
};

// ---------------------------------------------------------------------------
// producer-side helpers
// ---------------------------------------------------------------------------
void wait_consumed(Shared* s, uint64_t total, const char* msg) {
  auto t0 = clk::now();
  uint64_t spins = 0;
  for (;;) {
    uint64_t c = s->consumed.load(std::memory_order_seq_cst);
    if (c > total) {
      s->done.store(true, std::memory_order_release);
      fail("more tokens consumed than were ever published (state corruption)");
    }
    if (c == total) return;
    cpu_relax();
    if ((++spins & 0x3FFull) == 0) {
      if (clk::now() - t0 > NOTIFY_TIMEOUT) {
        s->done.store(true, std::memory_order_release);
        fail(msg);
      }
      std::this_thread::yield();
    }
  }
}

void shutdown(Shared* s, tf::NonblockingNotifier* nf) {
  s->stop.store(true, std::memory_order_seq_cst);
  auto t0 = clk::now();
  while (s->alive.load(std::memory_order_seq_cst) > 0) {
    nf->notify_all();
    s->beat.fetch_add(1, std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::microseconds(200));
    if (clk::now() - t0 > SHUTDOWN_TIMEOUT) {
      s->done.store(true, std::memory_order_release);
      fail("shutdown hang: waiters never came back from the wait protocol "
           "even though notify_all() was called repeatedly");
    }
  }
  s->done.store(true, std::memory_order_release);
}

// watchdog executed by the main thread while the round is running
void watch(Shared* s) {
  uint64_t last = s->beat.load(std::memory_order_relaxed);
  auto t0 = clk::now();
  while (!s->done.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    uint64_t cur = s->beat.load(std::memory_order_relaxed);
    if (cur != last) { last = cur; t0 = clk::now(); }
    else if (clk::now() - t0 > STALL_TIMEOUT) {
      fail("deadlock: no thread made any progress for 8s while a notification "
           "was raced against the prepare_wait()/commit_wait() window");
    }
  }
}

// ---------------------------------------------------------------------------
// Phase A: one waiter, notification issued *strictly inside* the window
// ---------------------------------------------------------------------------
void phaseA_waiter(Shared* s, tf::NonblockingNotifier* nf, uint64_t seed) {
  uint64_t rng = seed | 1;
  const size_t wid = 0;
  for (;;) {
    // fast path: predicate already true
    int t = s->tokens.load(std::memory_order_seq_cst);
    if (t > 0) {
      s->tokens.fetch_sub(1, std::memory_order_seq_cst);
      s->consumed.fetch_add(1, std::memory_order_seq_cst);
      s->beat.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    if (s->stop.load(std::memory_order_seq_cst)) break;

    nf->prepare_wait(wid);

    // ------------------ inside the prepare/commit window ------------------
    uint64_t myv = s->win.fetch_add(1, std::memory_order_seq_cst) + 1;  // odd
    for (int i = 0; i < SPIN_BUDGET; ++i) {
      if (s->ack.load(std::memory_order_seq_cst) == myv) break;
      cpu_relax();
    }
    s->win.fetch_add(1, std::memory_order_seq_cst);                     // even
    spin_n(static_cast<unsigned>(xs(rng) & 31u));
    // ------------------ re-check and finish the protocol ------------------
    if (s->tokens.load(std::memory_order_seq_cst) > 0 ||
        s->stop.load(std::memory_order_seq_cst)) {
      nf->cancel_wait(wid);
    }
    else {
      nf->commit_wait(wid);
    }
    s->beat.fetch_add(1, std::memory_order_relaxed);
  }
  s->alive.fetch_sub(1, std::memory_order_seq_cst);
}

void phaseA_producer(Shared* s, tf::NonblockingNotifier* nf, int iters, uint64_t seed) {
  uint64_t rng = seed | 1;
  uint64_t total = 0;
  for (int i = 0; i < iters; ++i) {
    // locate the waiter inside its prepare_wait()/commit_wait() window
    uint64_t v = 0;
    for (int k = 0; k < SPIN_BUDGET; ++k) {
      uint64_t x = s->win.load(std::memory_order_seq_cst);
      if (x & 1ull) { v = x; break; }
      cpu_relax();
    }

    if (v && (xs(rng) & 1u)) {
      // (a) publish predicate + notify while the waiter is provably parked
      //     between prepare_wait() and its predicate re-check
      s->tokens.fetch_add(1, std::memory_order_seq_cst);
      nf->notify_one();
      s->ack.store(v, std::memory_order_seq_cst);
    }
    else {
      // (b) release the waiter first, then race the notification against the
      //     re-check / commit_wait() transition itself
      if (v) s->ack.store(v, std::memory_order_seq_cst);
      spin_n(static_cast<unsigned>(xs(rng) & 127u));
      s->tokens.fetch_add(1, std::memory_order_seq_cst);
      nf->notify_one();
    }
    ++total;
    s->beat.fetch_add(1, std::memory_order_relaxed);

    wait_consumed(s, total,
      "lost wake-up: a token was published and notify_one() was issued while the "
      "waiter was between prepare_wait() and commit_wait(), but the waiter never "
      "woke up (4s)");
  }
  shutdown(s, nf);
}

void phaseA(int iters, uint64_t seed) {
  tf::NonblockingNotifier nf(1);
  Shared s;
  s.alive.store(1, std::memory_order_relaxed);
  std::thread w(phaseA_waiter,   &s, &nf, seed ^ 0x1234abcdull);
  std::thread p(phaseA_producer, &s, &nf, iters, seed ^ 0x9876fedcull);
  watch(&s);
  p.join();
  w.join();
  if (s.consumed.load() != static_cast<uint64_t>(iters)) {
    fail("phase A: number of consumed tokens differs from the number produced");
  }
  if (s.tokens.load() != 0) {
    fail("phase A: tokens left over after the round finished");
  }
  if (nf.num_waiters() != 0) {
    fail("phase A: notifier still reports committed waiters after every thread exited");
  }
}

// ---------------------------------------------------------------------------
// Phase B: several waiters, notification jittered across the whole window
// ---------------------------------------------------------------------------
constexpr int WB = 3;

void phaseB_waiter(size_t wid, Shared* s, tf::NonblockingNotifier* nf, uint64_t seed) {
  uint64_t rng = seed | 1;
  for (;;) {
    int t = s->tokens.load(std::memory_order_seq_cst);
    bool got = false;
    while (t > 0) {
      if (s->tokens.compare_exchange_weak(t, t - 1, std::memory_order_seq_cst,
                                                    std::memory_order_seq_cst)) {
        got = true;
        break;
      }
    }
    if (got) {
      s->consumed.fetch_add(1, std::memory_order_seq_cst);
      s->beat.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    if (s->stop.load(std::memory_order_seq_cst)) break;

    nf->prepare_wait(wid);

    // ------------------ inside the prepare/commit window ------------------
    s->in_window.fetch_add(1, std::memory_order_seq_cst);
    spin_n(8u + static_cast<unsigned>(xs(rng) & 255u));
    s->in_window.fetch_sub(1, std::memory_order_seq_cst);
    spin_n(static_cast<unsigned>(xs(rng) & 15u));   // widen recheck->commit gap
    // ----------------------------------------------------------------------

    if (s->tokens.load(std::memory_order_seq_cst) > 0 ||
        s->stop.load(std::memory_order_seq_cst)) {
      nf->cancel_wait(wid);
    }
    else {
      nf->commit_wait(wid);
    }
    s->beat.fetch_add(1, std::memory_order_relaxed);
  }
  s->alive.fetch_sub(1, std::memory_order_seq_cst);
}

void phaseB_producer(Shared* s, tf::NonblockingNotifier* nf, int iters, uint64_t seed) {
  uint64_t rng = seed | 1;
  uint64_t total = 0;
  for (int i = 0; i < iters; ++i) {
    // try to catch every waiter inside the window at the same time
    for (int k = 0; k < SPIN_BUDGET; ++k) {
      if (s->in_window.load(std::memory_order_seq_cst) >= WB) break;
      cpu_relax();
    }
    spin_n(static_cast<unsigned>(xs(rng) & 63u));

    int k = 1;
    switch (static_cast<int>(xs(rng) % 3u)) {
      case 0:
        k = 1;
        s->tokens.fetch_add(1, std::memory_order_seq_cst);
        nf->notify_one();
        break;
      case 1:
        k = WB;
        s->tokens.fetch_add(WB, std::memory_order_seq_cst);
        nf->notify_all();
        break;
      default:
        k = 1 + static_cast<int>(xs(rng) % static_cast<unsigned>(WB));
        s->tokens.fetch_add(k, std::memory_order_seq_cst);
        nf->notify_n(static_cast<size_t>(k));
        break;
    }
    total += static_cast<uint64_t>(k);
    s->beat.fetch_add(1, std::memory_order_relaxed);

    wait_consumed(s, total,
      "lost wake-up: tokens were published and notify_one/notify_n/notify_all was "
      "issued while waiters were between prepare_wait() and commit_wait(), but not "
      "all of them were consumed within 4s");
  }
  shutdown(s, nf);
}

void phaseB(int iters, uint64_t seed) {
  tf::NonblockingNotifier nf(WB);
  Shared s;
  s.alive.store(WB, std::memory_order_relaxed);
  std::vector<std::thread> ws;
  ws.reserve(WB);
  for (int i = 0; i < WB; ++i) {
    ws.emplace_back(phaseB_waiter, static_cast<size_t>(i), &s, &nf,
                    seed ^ (0xa5a5a5a5ull * static_cast<uint64_t>(i + 1)));
  }
  std::thread p(phaseB_producer, &s, &nf, iters, seed ^ 0x5deece66dull);
  watch(&s);
  p.join();
  for (auto& t : ws) t.join();

  if (s.tokens.load() != 0) {
    fail("phase B: tokens left over after the round finished");
  }
  if (nf.num_waiters() != 0) {
    fail("phase B: notifier still reports committed waiters after every thread exited");
  }
}

} // namespace

int main() {
  const auto   t_begin    = clk::now();
  const int    MAX_ROUNDS = 100000;
  const int    ITERS_A    = 1200;
  const int    ITERS_B    = 1200;
  const auto   BUDGET     = std::chrono::seconds(13);

  uint64_t seed = 0x9E3779B97F4A7C15ull;

  for (int r = 0; r < MAX_ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    seed = seed * 6364136223846793005ull + 1442695040888963407ull;

    phaseA(ITERS_A, seed ^ 0x0f0f0f0full);
    if (clk::now() - t_begin > BUDGET) break;

    phaseB(ITERS_B, seed ^ 0xf0f0f0f0ull);
    if (clk::now() - t_begin > BUDGET) break;
  }

  return 0;
}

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
// stress test for lost wakeups in tf::NonblockingNotifier
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

constexpr int  ROUNDS       = 1000;
constexpr auto GLOBAL_LIMIT = std::chrono::seconds(18);  // hard self-imposed budget

size_t                   N  = 8;
tf::NonblockingNotifier* nf = nullptr;   // intentionally leaked (dtor asserts on waiters)

std::atomic<uint64_t>  g_phase{0};      // episode tag armed by main
std::atomic<int>       g_count{0};      // per-episode completion counter
std::atomic<uint64_t>  g_release{0};    // phase-A predicate
std::atomic<int>       g_tokens{0};     // phase-B predicate
std::atomic<long long> g_consumed{0};
std::atomic<bool>      g_doneB{false};
std::atomic<bool>      g_quit{false};

clk::time_point g_start;

template <typename P>
bool spin_until(P pred, std::chrono::nanoseconds tmo) {
  auto dl = clk::now() + tmo;
  for (int i = 0;; ++i) {
    if (pred()) return true;
    if (clk::now() > dl) return pred();
    if (i < 256) std::this_thread::yield();
    else         std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

// waits until main arms episode `tag`; returns false if the test is shutting down
bool wait_phase(uint64_t tag) {
  auto dl = clk::now() + std::chrono::seconds(30);
  for (int i = 0;; ++i) {
    if (g_phase.load(std::memory_order_acquire) == tag) return true;
    if (g_quit.load(std::memory_order_acquire))         return false;
    if (clk::now() > dl) fail("worker stuck waiting for the next episode (internal timeout)");
    if (i < 256) std::this_thread::yield();
    else         std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

uint32_t xs(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

void tiny_spin(uint32_t& s) {
  uint32_t n = xs(s) & 0x7Fu;
  volatile uint32_t v = 0;
  for (uint32_t k = 0; k < n; ++k) v = v + 1;
  if ((n & 0x1Fu) == 0) std::this_thread::yield();
}

bool try_consume() {
  int t = g_tokens.load(std::memory_order_acquire);
  while (t > 0) {
    if (g_tokens.compare_exchange_weak(t, t - 1,
                                       std::memory_order_acq_rel,
                                       std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

void worker(size_t id) {
  uint32_t rs  = static_cast<uint32_t>(id) * 2654435761u + 12345u;
  uint64_t tag = 0;

  for (;;) {
    bool alive = true;

    // ---------------- phase A: 4 committed-waiter episodes -----------------
    for (int s = 0; s < 4; ++s) {
      ++tag;
      if (!wait_phase(tag)) { alive = false; break; }

      nf->prepare_wait(id);
      if (g_release.load(std::memory_order_acquire) == tag) {
        nf->cancel_wait(id);                 // (not taken: main releases later)
      }
      else {
        nf->commit_wait(id);                 // park as a committed waiter
      }
      g_count.fetch_add(1, std::memory_order_release);
    }
    if (!alive) break;

    // ---------------- phase B: racy token consumption ----------------------
    ++tag;
    if (!wait_phase(tag)) break;

    for (;;) {
      if (try_consume()) { g_consumed.fetch_add(1, std::memory_order_release); continue; }
      if (g_doneB.load(std::memory_order_acquire)) break;

      tiny_spin(rs);   // widen the prepare_wait/notify race window

      if (try_consume()) { g_consumed.fetch_add(1, std::memory_order_release); continue; }

      nf->prepare_wait(id);
      if (g_tokens.load(std::memory_order_acquire) > 0 ||
          g_doneB.load(std::memory_order_acquire)) {
        nf->cancel_wait(id);
        continue;
      }
      nf->commit_wait(id);
    }
    g_count.fetch_add(1, std::memory_order_release);
  }
}

void wake_all_and_wait(int expect, const char* msg) {
  auto dl = clk::now() + std::chrono::seconds(5);
  for (;;) {
    nf->notify_all();
    if (spin_until([&]{ return g_count.load(std::memory_order_acquire) >= expect; },
                   std::chrono::milliseconds(50))) {
      return;
    }
    if (clk::now() > dl) {
      std::fprintf(stderr, "  only %d of %d threads left the waiting set\n",
                   g_count.load(), expect);
      fail(msg);
    }
  }
}

} // namespace

int main() {

  g_start = clk::now();

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;
  N  = static_cast<size_t>(std::min(8u, std::max(4u, hc)));
  nf = new tf::NonblockingNotifier(N);   // never deleted on purpose

  std::vector<std::thread> ts;
  ts.reserve(N);
  for (size_t i = 0; i < N; ++i) ts.emplace_back(worker, i);

  uint64_t tag   = 0;
  int      round = 0;

  for (round = 1; round <= ROUNDS; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    // ================= phase A : exact wakeup accounting ====================
    for (int s = 0; s < 4; ++s) {

      size_t K;
      int    mode;   // 0 = notify_one, 1 = notify_n, 2 = notify_all
      switch (s) {
        case 0:  K = 1;         mode = 0; break;
        case 1:  K = N / 2;     mode = 1; break;
        case 2:  K = N - 1;     mode = 1; break;
        default: K = N;         mode = 2; break;
      }
      if (K == 0) K = 1;

      ++tag;
      g_count.store(0, std::memory_order_relaxed);
      g_release.store(0, std::memory_order_relaxed);
      g_phase.store(tag, std::memory_order_release);      // arm the episode

      // (1) force every thread into the committed (parked) waiter state
      if (!spin_until([&]{ return nf->num_waiters() == N; },
                      std::chrono::seconds(10))) {
        std::fprintf(stderr, "  committed waiters = %zu, expected %zu\n",
                     nf->num_waiters(), N);
        fail("threads never reached the committed waiter state (deadlock in commit_wait)");
      }

      // (2) publish the predicate, then notify exactly K waiters
      g_release.store(tag, std::memory_order_release);
      if      (mode == 0) nf->notify_one();
      else if (mode == 1) nf->notify_n(K);
      else                nf->notify_all();

      // (3) exactly K threads must wake up (timeout => lost wakeup / deadlock)
      if (!spin_until([&]{ return static_cast<size_t>(
                             g_count.load(std::memory_order_acquire)) >= K; },
                      std::chrono::seconds(5))) {
        std::fprintf(stderr,
                     "  round %d sub %d: notified %zu, woke %d, still committed %zu (of %zu)\n",
                     round, s, K, g_count.load(), nf->num_waiters(), N);
        fail("lost wakeup: fewer threads woke up than were notified");
      }

      // settle window: nobody else may wake up spontaneously
      std::this_thread::sleep_for(std::chrono::milliseconds(1));

      if (static_cast<size_t>(g_count.load(std::memory_order_acquire)) != K) {
        std::fprintf(stderr, "  round %d sub %d: notified %zu but %d woke up\n",
                     round, s, K, g_count.load());
        fail("too many threads woke up (over-notification / spurious wakeup)");
      }
      if (nf->num_waiters() != N - K) {
        std::fprintf(stderr,
                     "  round %d sub %d: expected %zu committed waiters left, got %zu\n",
                     round, s, N - K, nf->num_waiters());
        fail("unexpected number of committed waiters remaining after notify");
      }

      // (4) the untouched waiters must still be wakeable
      if (K < N) {
        wake_all_and_wait(static_cast<int>(N),
                          "deadlock: remaining committed waiters were never woken by notify_all");
      }
    }

    // ================= phase B : racy prepare/commit window =================
    ++tag;
    g_count.store(0, std::memory_order_relaxed);
    g_tokens.store(0, std::memory_order_relaxed);
    g_consumed.store(0, std::memory_order_relaxed);
    g_doneB.store(false, std::memory_order_relaxed);
    g_phase.store(tag, std::memory_order_release);

    const long long T = static_cast<long long>(N) * 2;
    for (long long i = 0; i < T; ++i) {
      long long before = g_consumed.load(std::memory_order_acquire);

      // alternate: sometimes all threads are committed waiters, sometimes racing
      if ((i & 1) == 0) {
        spin_until([&]{ return nf->num_waiters() == N; }, std::chrono::milliseconds(20));
      }

      g_tokens.fetch_add(1, std::memory_order_release);   // predicate first
      switch (i % 3) {                                    // then notify
        case 0:  nf->notify_one();  break;
        case 1:  nf->notify_n(1);   break;
        default: nf->notify_all();  break;
      }

      if (!spin_until([&]{ return g_consumed.load(std::memory_order_acquire) > before; },
                      std::chrono::seconds(5))) {
        std::fprintf(stderr,
                     "  round %d token %lld: consumed=%lld tokens=%d committed=%zu\n",
                     round, i, g_consumed.load(), g_tokens.load(), nf->num_waiters());
        fail("lost wakeup: a posted token was never consumed after notify (deadlock)");
      }
    }

    g_doneB.store(true, std::memory_order_release);
    wake_all_and_wait(static_cast<int>(N),
                      "deadlock: threads never left the phase-B wait loop");

    if (clk::now() - g_start > GLOBAL_LIMIT) break;
  }

  g_quit.store(true, std::memory_order_release);
  nf->notify_all();
  for (auto& t : ts) t.join();

  std::fprintf(stderr, "no bug found after %d rounds\n", std::min(round, ROUNDS));
  return 0;
}

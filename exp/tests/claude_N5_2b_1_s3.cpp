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
// Lost-wakeup stress test for tf::NonblockingNotifier
//
// Per round:
//   1. every worker executes prepare_wait() + commit_wait() and parks;
//      the main thread spins on num_waiters() until *all* N workers are
//      committed waiters (so no notification can be absorbed by a pre-waiter);
//   2. a controlled number k of wakeups is issued (notify_one / notify_n /
//      notify_all / several concurrent notifier threads);
//   3. the main thread waits, with a timeout, for exactly k workers to return
//      from commit_wait(); a timeout means a wakeup was lost (deadlock),
//      more than k means a spurious wakeup;
//   4. the remaining N-k waiters are released with a single notify_all(),
//      again with a timeout, and the round ends only when all N workers are
//      parked on the round gate (so rounds never overlap).
// ---------------------------------------------------------------------------

#include <algorithm>
#include <random>
#include <cstdint>
#include <cinttypes>

namespace {

std::atomic<bool>     g_stop {false};   // shutdown request
std::atomic<uint64_t> g_gate {0};       // round gate: workers proceed when gate >= myround
std::atomic<uint64_t> g_woken{0};       // number of workers that left commit_wait() this round

char g_buf[512];

template <typename P>
bool spin_until(P&& p, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  unsigned spins = 0;
  while(!p()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    if(++spins < 2000) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
  return true;
}

void worker_main(tf::NonblockingNotifier* nf, size_t wid) {

  uint64_t myround = 0;

  for(;;) {

    if(g_stop.load(std::memory_order_seq_cst)) {
      return;
    }

    // two-phase wait protocol; the predicate here is "g_stop"
    nf->prepare_wait(wid);
    if(g_stop.load(std::memory_order_seq_cst)) {
      nf->cancel_wait(wid);
      return;
    }
    nf->commit_wait(wid);   // parks until notified

    g_woken.fetch_add(1, std::memory_order_seq_cst);
    ++myround;

    // park on the round gate so a woken worker never re-enters the notifier
    // in the middle of the round being measured
    uint64_t g = g_gate.load(std::memory_order_acquire);
    while(g < myround) {
      g_gate.wait(g, std::memory_order_relaxed);
      g = g_gate.load(std::memory_order_acquire);
    }
  }
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  size_t N = static_cast<size_t>(hc) * 2;
  if(N < 4)  N = 4;
  if(N > 32) N = 32;

  tf::NonblockingNotifier notifier(N);

  std::vector<std::thread> workers;
  workers.reserve(N);
  for(size_t i = 0; i < N; ++i) {
    workers.emplace_back(worker_main, &notifier, i);
  }

  std::mt19937 rng(0x5eed1234u);

  const auto t0        = std::chrono::steady_clock::now();
  const auto budget    = std::chrono::seconds(15);
  const auto timeout   = std::chrono::milliseconds(4000);
  const int  max_round = 1000;

  for(int round = 1; round <= max_round; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    if(g_woken.load(std::memory_order_seq_cst) != 0) {
      fail("internal invariant broken: wake counter was not reset at round start");
    }

    // ---- (1) force every worker into the committed waiter state -----------
    if(!spin_until([&]{ return notifier.num_waiters() == N; }, timeout)) {
      std::snprintf(g_buf, sizeof(g_buf),
        "timeout: only %zu of %zu threads reached the committed waiter state "
        "(woken=%llu) -- a thread is stuck or a previous wakeup was lost",
        notifier.num_waiters(), N,
        (unsigned long long)g_woken.load(std::memory_order_seq_cst));
      fail(g_buf);
    }

    // ---- (2) issue exactly k wakeups --------------------------------------
    size_t k = 0;
    const int mode = round % 5;
    std::vector<std::thread> notifiers;
    std::atomic<int> go{0};

    if(mode == 0) {
      k = 1;
      notifier.notify_one();
    }
    else if(mode == 1) {
      k = 1 + (rng() % (N - 1));            // 1 .. N-1
      notifier.notify_n(k);
    }
    else if(mode == 2) {
      k = N;
      notifier.notify_all();
    }
    else if(mode == 3) {
      // several notifier threads racing with notify_one()
      k = 1 + (rng() % N);                  // 1 .. N
      const size_t T = std::min<size_t>(k, 4);
      const size_t base = k / T, rem = k % T;
      for(size_t i = 0; i < T; ++i) {
        const size_t cnt = base + (i < rem ? 1u : 0u);
        notifiers.emplace_back([&notifier, &go, cnt]{
          while(go.load(std::memory_order_acquire) == 0) {
            std::this_thread::yield();
          }
          for(size_t j = 0; j < cnt; ++j) {
            notifier.notify_one();
          }
        });
      }
      go.store(1, std::memory_order_release);
      for(auto& t : notifiers) t.join();
    }
    else {
      // two notifier threads racing with notify_n()
      const size_t a = 1 + (rng() % (N - 1));      // 1 .. N-1
      const size_t b = 1 + (rng() % (N - a));      // 1 .. N-a  (a+b <= N, b < N)
      k = a + b;
      for(size_t x : {a, b}) {
        notifiers.emplace_back([&notifier, &go, x]{
          while(go.load(std::memory_order_acquire) == 0) {
            std::this_thread::yield();
          }
          notifier.notify_n(x);
        });
      }
      go.store(1, std::memory_order_release);
      for(auto& t : notifiers) t.join();
    }

    // ---- (3) exactly k threads must wake up -------------------------------
    if(!spin_until([&]{ return g_woken.load(std::memory_order_seq_cst) >= k; }, timeout)) {
      std::snprintf(g_buf, sizeof(g_buf),
        "lost wakeup (round %d, mode %d): expected %zu wakeups from %zu committed "
        "waiters but only %llu thread(s) woke up within the timeout "
        "(committed waiters still parked: %zu)",
        round, mode, k, N,
        (unsigned long long)g_woken.load(std::memory_order_seq_cst),
        notifier.num_waiters());
      fail(g_buf);
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(3));   // settle

    const uint64_t w = g_woken.load(std::memory_order_seq_cst);
    if(w != k) {
      std::snprintf(g_buf, sizeof(g_buf),
        "spurious wakeup (round %d, mode %d): expected exactly %zu wakeups "
        "but %llu threads left commit_wait()",
        round, mode, k, (unsigned long long)w);
      fail(g_buf);
    }

    const size_t remaining = notifier.num_waiters();
    if(remaining != N - k) {
      std::snprintf(g_buf, sizeof(g_buf),
        "inconsistent waiter accounting (round %d, mode %d): %llu woken + %zu "
        "still committed != %zu total threads",
        round, mode, (unsigned long long)w, remaining, N);
      fail(g_buf);
    }

    // ---- (4) release the remaining waiters with a single notify_all() -----
    if(k < N) {
      notifier.notify_all();
      if(!spin_until([&]{ return g_woken.load(std::memory_order_seq_cst) >= N; }, timeout)) {
        std::snprintf(g_buf, sizeof(g_buf),
          "lost wakeup in notify_all (round %d): only %llu of %zu threads woke up; "
          "%zu committed waiter(s) never unparked",
          round, (unsigned long long)g_woken.load(std::memory_order_seq_cst), N,
          notifier.num_waiters());
        fail(g_buf);
      }
    }

    if(g_woken.load(std::memory_order_seq_cst) != N) {
      std::snprintf(g_buf, sizeof(g_buf),
        "wake counter overflow (round %d): %llu wakeups for %zu threads",
        round, (unsigned long long)g_woken.load(std::memory_order_seq_cst), N);
      fail(g_buf);
    }

    if(notifier.num_waiters() != 0) {
      std::snprintf(g_buf, sizeof(g_buf),
        "waiters remain after all threads reported waking (round %d): %zu",
        round, notifier.num_waiters());
      fail(g_buf);
    }

    // ---- next round --------------------------------------------------------
    g_woken.store(0, std::memory_order_seq_cst);

    const bool last = (round == max_round) ||
                      (std::chrono::steady_clock::now() - t0 > budget);
    if(last) {
      break;    // leave all workers parked on the gate
    }

    g_gate.fetch_add(1, std::memory_order_seq_cst);
    g_gate.notify_all();
  }

  // shutdown: every worker is parked on the gate here, not inside the notifier
  g_stop.store(true, std::memory_order_seq_cst);
  g_gate.fetch_add(1, std::memory_order_seq_cst);
  g_gate.notify_all();

  for(auto& t : workers) {
    t.join();
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

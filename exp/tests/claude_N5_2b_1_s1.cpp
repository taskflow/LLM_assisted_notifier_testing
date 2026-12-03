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
// ---------------------------------------------------------------------------
#include <algorithm>
#include <random>
#include <cstdint>

namespace {

using Clock = std::chrono::steady_clock;
using Ms    = std::chrono::milliseconds;
using Us    = std::chrono::microseconds;

std::atomic<bool> g_finished{false};

template <typename... Args>
[[noreturn]] void failf(const char* fmt, Args... args) {
  static char buf[512];
  std::snprintf(buf, sizeof(buf), fmt, args...);
  fail(buf);
}

// cache-line isolated per-thread wake counter
struct alignas(64) PadCount {
  std::atomic<uint64_t> v{0};
  char _pad[64 - sizeof(std::atomic<uint64_t>)];
};

// global watchdog: turns any deadlock into a reported detection instead of a
// harness kill.  Touches only globals + its by-value argument.
void watchdog(Clock::time_point dl) {
  for(;;) {
    if(g_finished.load(std::memory_order_relaxed)) return;
    if(Clock::now() >= dl) {
      fail("global watchdog fired: the test could not finish -- a waiter is "
           "permanently blocked (lost wakeup / deadlock)");
    }
    std::this_thread::sleep_for(Ms(20));
  }
}

} // namespace

int main() {

  const auto t0     = Clock::now();
  const auto t_stop = t0 + std::chrono::seconds(14);   // stop starting rounds
  std::thread(watchdog, t0 + std::chrono::seconds(23)).detach();

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  // oversubscribe on purpose: preemption widens the commit/park race window
  const size_t N = std::min<size_t>(16, std::max<size_t>(4, size_t(hc) * 2));

  tf::NonblockingNotifier notifier(N);

  std::atomic<int>      tokens{0};      // the wait predicate (work items)
  std::atomic<uint64_t> consumed{0};
  std::atomic<uint64_t> wake_total{0};  // # of returns from commit_wait()
  std::atomic<bool>     quit{false};
  std::vector<PadCount> wakes(N);

  // -------------------------------------------------------------------------
  // workers: canonical two-phase wait protocol
  // -------------------------------------------------------------------------
  std::vector<std::thread> workers;
  workers.reserve(N);
  for(size_t i = 0; i < N; ++i) {
    workers.emplace_back([&, wid = i] {
      for(;;) {
        // try to consume a token
        int t = tokens.load(std::memory_order_acquire);
        bool took = false;
        while(t > 0) {
          if(tokens.compare_exchange_weak(t, t - 1,
                std::memory_order_acq_rel, std::memory_order_acquire)) {
            took = true;
            break;
          }
        }
        if(took) {
          consumed.fetch_add(1, std::memory_order_release);
          continue;
        }
        if(quit.load(std::memory_order_acquire)) return;

        notifier.prepare_wait(wid);
        if(tokens.load(std::memory_order_acquire) > 0 ||
           quit.load(std::memory_order_acquire)) {
          notifier.cancel_wait(wid);
          continue;
        }
        notifier.commit_wait(wid);                       // park here
        wakes[wid].v.fetch_add(1, std::memory_order_relaxed);
        wake_total.fetch_add(1, std::memory_order_release);
      }
    });
  }

  // -------------------------------------------------------------------------
  // helpers
  // -------------------------------------------------------------------------
  auto all_parked = [&] { return notifier.num_waiters() == N; };

  auto spin_until = [](auto pred, Ms timeout) -> bool {
    const auto dl = Clock::now() + timeout;
    unsigned spin = 0;
    while(!pred()) {
      if(((++spin) & 0xFFu) == 0) {
        if(Clock::now() > dl) return false;
        std::this_thread::sleep_for(Us(50));
      }
      else {
        std::this_thread::yield();
      }
    }
    return true;
  };

  std::vector<uint64_t> base(N, 0);

  // (1) force every thread into the committed waiter state,
  // (3) notify a known amount and require exactly that many wakeups.
  auto exact_check = [&](uint64_t rnd, size_t k, int how) {
    if(!spin_until(all_parked, Ms(3000))) {
      failf("round %llu: only %zu of %zu threads reached the committed waiter "
            "state within 3s -- a waiter is stuck (lost wakeup)",
            (unsigned long long)rnd, notifier.num_waiters(), N);
    }
    for(size_t i = 0; i < N; ++i) {
      base[i] = wakes[i].v.load(std::memory_order_relaxed);
    }
    const uint64_t base_total = wake_total.load(std::memory_order_acquire);

    switch(how) {
      case 0:  notifier.notify_one();  break;
      case 1:  notifier.notify_n(k);   break;
      default: notifier.notify_all();  break;
    }

    // (2) bounded wait -> detects the lost wakeup / deadlock
    if(!spin_until([&] {
         return wake_total.load(std::memory_order_acquire) - base_total >= k;
       }, Ms(3000))) {
      failf("round %llu: LOST WAKEUP -- notified %zu committed waiter(s) "
            "(%s) but only %llu woke up within 3s (num_waiters=%zu)",
            (unsigned long long)rnd, k,
            how == 0 ? "notify_one" : (how == 1 ? "notify_n" : "notify_all"),
            (unsigned long long)(wake_total.load(std::memory_order_acquire) - base_total),
            notifier.num_waiters());
    }

    // give any surplus wakeup a chance to show up
    std::this_thread::sleep_for(Us(500));
    const uint64_t got = wake_total.load(std::memory_order_acquire) - base_total;
    if(got != k) {
      failf("round %llu: wrong wakeup count -- expected exactly %zu, observed %llu",
            (unsigned long long)rnd, k, (unsigned long long)got);
    }
    // for a single pop / a full drain the wakeups must hit distinct threads
    if(k == 1 || k == N) {
      size_t distinct = 0;
      for(size_t i = 0; i < N; ++i) {
        distinct += (wakes[i].v.load(std::memory_order_relaxed) != base[i]);
      }
      if(distinct != k) {
        failf("round %llu: expected exactly %zu distinct thread(s) to wake up, "
              "but %zu did", (unsigned long long)rnd, k, distinct);
      }
    }
  };

  // -------------------------------------------------------------------------
  // rounds
  // -------------------------------------------------------------------------
  std::mt19937_64 rng(0xC0FFEEULL);
  uint64_t round = 0;
  const uint64_t MAX_ROUNDS = 4000;
  volatile unsigned sink = 0;

  while(round < MAX_ROUNDS && Clock::now() < t_stop) {

    ++round;
    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)round);

    // ---------------- phase A : exact wakeup accounting -------------------
    const size_t k1 = 1 + static_cast<size_t>(rng() % (N - 1));   // [1, N-1]
    exact_check(round, k1, (k1 == 1 && (rng() & 1u)) ? 0 : 1);
    exact_check(round, N, 2);                                     // notify_all

    // ---------------- phase B : commit/notify race churn ------------------
    // One token at a time: every worker is constantly cycling through
    // prepare_wait -> commit_wait -> park -> unpark while notifications land
    // at randomized points of that path.
    const int      nmode = static_cast<int>(round % 3);
    const uint64_t W     = (nmode == 2) ? 300u : 1500u;

    for(uint64_t i = 0; i < W; ++i) {

      tokens.fetch_add(1, std::memory_order_release);

      // randomized micro-delay: samples different points of the waiter's
      // commit/park path with the notification.
      const unsigned d = static_cast<unsigned>(rng() % 48);
      for(unsigned z = 0; z < d; ++z) { sink = sink + 1; }

      switch(nmode) {
        case 0:  notifier.notify_one(); break;
        case 1:  notifier.notify_n(1 + static_cast<size_t>(rng() % 2)); break;
        default: notifier.notify_all(); break;
      }

      // (2) bounded wait for the token to be picked up
      const auto dl = Clock::now() + Ms(3000);
      unsigned spin = 0;
      while(tokens.load(std::memory_order_acquire) != 0) {
        ++spin;
        if(spin < 256u) continue;
        std::this_thread::yield();
        if((spin & 0xFFFu) == 0 && Clock::now() > dl) {
          failf("round %llu: LOST WAKEUP -- token #%llu was still unconsumed "
                "3s after the notification (num_waiters=%zu of %zu, "
                "consumed=%llu) -- a worker parked despite pending work",
                (unsigned long long)round, (unsigned long long)i,
                notifier.num_waiters(), N,
                (unsigned long long)consumed.load(std::memory_order_acquire));
        }
      }

      if((i & 63u) == 0 && Clock::now() > t_stop) break;
    }
  }

  // -------------------------------------------------------------------------
  // teardown
  // -------------------------------------------------------------------------
  if(!spin_until(all_parked, Ms(3000))) {
    failf("teardown: only %zu of %zu threads returned to the committed waiter "
          "state -- a waiter is stuck (lost wakeup)", notifier.num_waiters(), N);
  }

  std::atomic<bool> joining{false};
  quit.store(true, std::memory_order_release);
  notifier.notify_all();

  // keep nudging while joining; a genuinely lost waiter is not on the stack
  // any more, so this cannot mask a real bug -- the watchdog still fires.
  std::thread nudger([&] {
    while(!joining.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(Ms(25));
      notifier.notify_all();
    }
  });

  for(auto& w : workers) w.join();
  joining.store(true, std::memory_order_release);
  nudger.join();

  g_finished.store(true, std::memory_order_relaxed);

  std::fprintf(stderr,
    "OK: %llu rounds, %llu tokens consumed, %llu wakeups, %zu threads, "
    "no lost wakeup detected\n",
    (unsigned long long)round,
    (unsigned long long)consumed.load(),
    (unsigned long long)wake_total.load(),
    N);

  return 0;
}

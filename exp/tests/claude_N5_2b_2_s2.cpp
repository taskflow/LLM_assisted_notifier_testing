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

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::microseconds;
using std::chrono::seconds;

namespace {

inline void spin_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t operator()() {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
  }
};

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;

  int N = static_cast<int>(2u * hc);        // oversubscribe: widens the window
  if(N < 4)  N = 4;
  if(N > 24) N = 24;

  std::fprintf(stderr, "workers=%d\n", N);

  tf::NonblockingNotifier notifier(static_cast<size_t>(N));

  // wait predicate: monotone generation counter published by the main thread
  std::atomic<uint64_t> cycle{0};
  // barrier: releases the workers into the wait protocol for a given cycle
  std::atomic<uint64_t> start{0};
  std::atomic<int>      arrived{0};
  std::atomic<int>      exited{0};
  std::atomic<bool>     stop{false};

  std::vector<std::thread> ts;
  ts.reserve(static_cast<size_t>(N));

  for(int i = 0; i < N; ++i) {
    ts.emplace_back([&, wid = static_cast<size_t>(i)] {
      uint64_t c     = 1;
      uint64_t spins = 0;
      for(;;) {
        // ---- barrier: wait to be released into cycle c -------------------
        while(start.load(std::memory_order_acquire) < c) {
          if(stop.load(std::memory_order_acquire)) {
            exited.fetch_add(1, std::memory_order_release);
            return;
          }
          if(((++spins) & 0xFF) == 0) std::this_thread::yield();
          else                        spin_pause();
        }
        if(stop.load(std::memory_order_acquire)) {
          exited.fetch_add(1, std::memory_order_release);
          return;
        }

        // ---- two-phase wait on the monotone predicate --------------------
        while(cycle.load(std::memory_order_seq_cst) < c) {
          notifier.prepare_wait(wid);
          if(cycle.load(std::memory_order_seq_cst) >= c ||
             stop.load(std::memory_order_seq_cst)) {
            notifier.cancel_wait(wid);
            break;
          }
          notifier.commit_wait(wid);   // parks; must be woken by the notifier
        }

        if(stop.load(std::memory_order_acquire)) {
          exited.fetch_add(1, std::memory_order_release);
          return;
        }
        arrived.fetch_add(1, std::memory_order_release);
        ++c;
      }
    });
  }

  const auto t0            = clk::now();
  const auto round_deadline = t0 + seconds(15);   // stop launching work here
  const int  MAX_ROUNDS     = 200000;

  Rng rng(0x243F6A8885A308D3ull);

  uint64_t c        = 0;
  int      inner    = 4;
  bool     timeup   = false;
  int      lastround = 0;

  for(int round = 1; round <= MAX_ROUNDS && !timeup; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);
    lastround = round;

    const auto rbegin = clk::now();

    for(int k = 0; k < inner; ++k) {

      if(clk::now() > round_deadline) { timeup = true; break; }

      ++c;
      arrived.store(0, std::memory_order_relaxed);
      start.store(c, std::memory_order_release);   // release the workers

      const uint64_t r    = rng();
      const int      mode = static_cast<int>(r % 6);

      // ---- jitter: sweep the notification across the race window --------
      switch(mode) {
        case 0:                                     // notify immediately
          break;
        case 1: {                                   // sub-microsecond sweep
          const int spins = static_cast<int>((r >> 8) % 4096);
          for(int s = 0; s < spins; ++s) spin_pause();
          break;
        }
        case 2: {
          const int y = static_cast<int>((r >> 8) % 4) + 1;
          for(int s = 0; s < y; ++s) std::this_thread::yield();
          break;
        }
        case 3:                                     // everybody parked
          std::this_thread::sleep_for(microseconds((r >> 8) % 200));
          break;
        case 4: {                                   // targeted: N-1 parked
          const auto d = clk::now() + milliseconds(50);
          while(notifier.num_waiters() < static_cast<size_t>(N - 1) &&
                clk::now() < d) {
            spin_pause();
          }
          break;
        }
        default: {                                  // mixed populations
          const size_t target =
            static_cast<size_t>((r >> 8) % static_cast<uint64_t>(N + 1));
          const auto d = clk::now() + milliseconds(20);
          while(notifier.num_waiters() < target && clk::now() < d) {
            spin_pause();
          }
          break;
        }
      }

      // ---- publish the predicate, then notify ---------------------------
      cycle.store(c, std::memory_order_seq_cst);

      const int type = static_cast<int>((r >> 32) % 4);
      if(type <= 1) {
        // strict single-shot: one notify_all must release *every* waiter
        notifier.notify_all();
      }

      const auto wdl = clk::now() + seconds(4);
      uint64_t   w   = 0;
      while(arrived.load(std::memory_order_acquire) != N) {

        if(type == 2) {
          notifier.notify_one();
        }
        else if(type == 3) {
          notifier.notify_n(
            static_cast<size_t>(1 + ((r >> 40) % static_cast<uint64_t>(N))));
        }

        if(clk::now() > wdl) {
          // rescue: if extra notifications revive them, the original
          // notification was lost while they were already committed.
          for(int a = 0; a < 50; ++a) {
            notifier.notify_all();
            if(arrived.load(std::memory_order_acquire) == N) break;
            std::this_thread::sleep_for(milliseconds(1));
          }
          std::fprintf(stderr,
            "stall: cycle=%llu mode=%d type=%d arrived=%d/%d committed=%zu\n",
            (unsigned long long)c, mode, type,
            arrived.load(), N, notifier.num_waiters());
          if(arrived.load(std::memory_order_acquire) == N) {
            fail("lost wakeup: waiters stayed parked with the predicate "
                 "already satisfied and only woke after extra notifications");
          }
          fail("lost wakeup: waiter parked forever although the predicate was "
               "published before the notification");
        }

        if(((++w) & 0x3F) == 0) std::this_thread::yield();
        else                    spin_pause();
      }
    }

    // adapt the amount of work per round so the whole budget is used
    const auto rdur = clk::now() - rbegin;
    if(rdur < milliseconds(1)) {
      if(inner < 1024) inner *= 2;
    }
    else if(rdur > milliseconds(20)) {
      if(inner > 1) inner /= 2;
    }

    if(clk::now() > round_deadline) timeup = true;
  }

  // ---- clean shutdown: everyone is parked at the barrier here ------------
  stop.store(true, std::memory_order_release);
  start.store(c + 1000, std::memory_order_release);

  const auto sdl = clk::now() + seconds(2);
  while(exited.load(std::memory_order_acquire) != N) {
    notifier.notify_all();
    std::this_thread::yield();
    if(clk::now() > sdl) {
      fail("shutdown stalled: a waiter is stuck inside the notifier");
    }
  }

  for(auto& t : ts) t.join();

  std::fprintf(stderr, "no bug found (%d rounds, %llu cycles)\n",
               lastround, (unsigned long long)c);
  return 0;
}

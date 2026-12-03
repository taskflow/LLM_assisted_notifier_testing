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
// Lost-wakeup stress test for tf::NonblockingNotifier.
//
// Protocol per cycle (driven by main):
//   ack = 0; ++gen; <notify pattern>; notify_all();  wait until ack == W
// Every waiter thread must observe the new generation and acknowledge it.
// A waiter that is parked with a clobbered/lost notification can never
// acknowledge again -> the barrier stalls -> we report a lost wakeup.
// ---------------------------------------------------------------------------

int main() {

  using clk = std::chrono::steady_clock;

  const auto t_start        = clk::now();
  const auto stress_budget  = std::chrono::seconds(14);   // total stress time
  const auto soft_deadline  = std::chrono::milliseconds(200);  // then pause hammers
  const auto hard_deadline  = std::chrono::milliseconds(2700); // then declare failure
  const int  CYCLES_PER_ROUND = 64;

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;

  // heavy oversubscription: maximizes the chance of being preempted inside the
  // window between pushing onto the waiter stack and storing kWaiting.
  size_t W = static_cast<size_t>(hc) * 3;
  if(W < 8)  W = 8;
  if(W > 48) W = 48;
  const size_t H = 2;   // notify hammer threads

  std::fprintf(stderr, "config: waiters=%zu hammers=%zu hw=%u\n", W, H, hc);

  tf::NonblockingNotifier notifier(W);

  std::atomic<uint64_t> gen{0};      // the wait predicate (generation counter)
  std::atomic<uint64_t> ack{0};      // acknowledgements for the current gen
  std::atomic<bool>     stop{false};
  std::atomic<bool>     hpause{false};
  std::atomic<uint64_t> exited{0};

  std::vector<std::thread> waiters;
  std::vector<std::thread> hammers;
  waiters.reserve(W);
  hammers.reserve(H);

  // ------------------------------------------------------------------ waiters
  for(size_t i = 0; i < W; ++i) {
    waiters.emplace_back([&, i]{
      uint64_t mygen = 0;
      for(;;) {
        // two-phase wait until the generation changes
        for(;;) {
          if(gen.load(std::memory_order_seq_cst) != mygen) break;
          if(stop.load(std::memory_order_relaxed))         break;
          notifier.prepare_wait(i);
          if(gen.load(std::memory_order_seq_cst) != mygen ||
             stop.load(std::memory_order_relaxed)) {
            notifier.cancel_wait(i);
            break;
          }
          notifier.commit_wait(i);   // may park; must be woken by notify_*
        }
        if(stop.load(std::memory_order_relaxed)) break;
        mygen = gen.load(std::memory_order_seq_cst);
        ack.fetch_add(1, std::memory_order_seq_cst);
      }
      exited.fetch_add(1, std::memory_order_release);
    });
  }

  // ------------------------------------------------------------------ hammers
  // notify_one() pops the TOP of the waiter stack, i.e. the waiter that pushed
  // itself most recently -- precisely the one sitting in the race window.
  for(size_t h = 0; h < H; ++h) {
    hammers.emplace_back([&, h]{
      uint64_t k = h;
      while(!stop.load(std::memory_order_relaxed)) {
        if(hpause.load(std::memory_order_relaxed)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          continue;
        }
        if((k & 15u) == 15u) {
          notifier.notify_n(2);
        }
        else {
          notifier.notify_one();
        }
        ++k;
        if((k & 2047u) == 0) {
          std::this_thread::yield();
        }
      }
      exited.fetch_add(1, std::memory_order_release);
    });
  }

  // ------------------------------------------------------------ barrier waiter
  uint64_t cycles = 0;
  int      round  = 0;

  auto wait_for_all_acks = [&](int r, int c) {
    auto t0 = clk::now();
    bool paused = false;
    for(;;) {
      // short spin
      for(int s = 0; s < 128; ++s) {
        if(ack.load(std::memory_order_seq_cst) >= W) {
          if(paused) hpause.store(false, std::memory_order_relaxed);
          return;
        }
      }
      auto el = clk::now() - t0;
      if(!paused && el > soft_deadline) {
        // free all CPUs so that a merely-slow thread can finish promptly;
        // deliberately issue NO further notification here.
        hpause.store(true, std::memory_order_relaxed);
        paused = true;
      }
      if(el > hard_deadline) {
        std::fprintf(stderr,
          "stall: round=%d cycle=%d gen=%llu ack=%llu/%zu committed_waiters=%zu\n",
          r, c,
          (unsigned long long)gen.load(),
          (unsigned long long)ack.load(),
          W,
          notifier.num_waiters());
        fail("lost wakeup: a committed waiter never woke up after "
             "predicate update + notify_all (notification swallowed while parking)");
      }
      if(paused) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      else {
        std::this_thread::yield();
      }
    }
  };

  // ---------------------------------------------------------------- main loop
  while(clk::now() - t_start < stress_budget) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    for(int c = 0; c < CYCLES_PER_ROUND; ++c) {

      ack.store(0, std::memory_order_seq_cst);
      gen.fetch_add(1, std::memory_order_seq_cst);   // publish the predicate

      // vary the notification path to exercise every pop/unpark route
      switch(c & 3) {
        case 0:
          break;
        case 1:
          for(size_t k = 0; k < W / 2; ++k) notifier.notify_one();
          break;
        case 2:
          notifier.notify_n(1 + W / 4);
          break;
        default:
          for(size_t k = 0; k < W; ++k) notifier.notify_one();
          break;
      }

      // A single notify_all() after the predicate store is sufficient for a
      // correct notifier: every waiter is either released here or observes the
      // new generation at its post-prepare_wait recheck.
      notifier.notify_all();

      wait_for_all_acks(round, c);
      ++cycles;

      if(clk::now() - t_start >= stress_budget) break;
    }
  }

  // ----------------------------------------------------------------- shutdown
  stop.store(true, std::memory_order_seq_cst);
  hpause.store(false, std::memory_order_relaxed);

  const auto t_sd = clk::now();
  while(exited.load(std::memory_order_acquire) < W + H) {
    notifier.notify_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if(clk::now() - t_sd > std::chrono::seconds(3)) {
      std::fprintf(stderr, "shutdown stall: exited=%llu/%zu\n",
        (unsigned long long)exited.load(), W + H);
      fail("lost wakeup: waiter failed to leave commit_wait after stop + repeated notify_all");
    }
  }

  for(auto& t : waiters) t.join();
  for(auto& t : hammers) t.join();

  std::fprintf(stderr, "no bug found: %d rounds, %llu barrier cycles, ~%llu parks attempted\n",
    round, (unsigned long long)cycles, (unsigned long long)(cycles * W));

  return 0;
}

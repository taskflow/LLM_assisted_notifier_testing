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
// Protocol per round:
//   1. All N worker threads run prepare_wait() -> commit_wait() and park.
//      The main thread waits (with a timeout) until num_waiters() == N, i.e.
//      until *every* thread is a fully committed waiter.  This removes all
//      benign races and makes any missed wakeup a genuine bug.
//   2. The main thread issues exactly K wakeup tokens (notify_one /
//      notify_n / notify_all).
//   3. Exactly K threads must return from commit_wait():
//        - fewer  -> lost wakeup (detected via timeout)
//        - more   -> spurious wakeup / double pop
//   4. The remaining N-K threads are released with notify_all(); all of them
//      must wake, otherwise a wakeup was lost.
//
// Every blocking wait in the main thread is bounded by a timeout, so a
// deadlocked notifier is reported instead of hanging the harness.
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

template <typename P>
static bool spin_until(P&& pred, std::chrono::milliseconds timeout) {
  auto t0 = clk::now();
  unsigned spins = 0;
  while(!pred()) {
    if(clk::now() - t0 > timeout) {
      return false;
    }
    if(++spins < 256) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
  return true;
}

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  const unsigned N = (hw < 4u) ? 4u : (hw > 12u ? 12u : hw);

  const auto TIMEOUT      = std::chrono::milliseconds(4000);
  const auto TEST_DEADLINE= clk::now() + std::chrono::seconds(15);
  const unsigned MAX_ROUND= 1000;

  std::fprintf(stderr, "nonblocking notifier stress test with %u threads\n", N);

  // heap-allocated so that a fail()/exit() while threads are parked cannot
  // trip the notifier's destructor assertion
  tf::NonblockingNotifier* notifier = new tf::NonblockingNotifier(N);

  std::atomic<unsigned> phase{0};   // round ticket handed out by the main thread
  std::atomic<unsigned> woke {0};   // number of threads back from commit_wait()
  std::atomic<bool>     stop {false};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(unsigned i=0; i<N; i++) {
    threads.emplace_back([&, i]{
      unsigned local = 0;
      uint64_t rng = 0x9E3779B97F4A7C15ull * (i + 1) + 12345u;
      for(;;) {
        // wait for the main thread to open the next round
        phase.wait(local, std::memory_order_acquire);
        local = phase.load(std::memory_order_acquire);
        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        // cheap xorshift for timing jitter
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;

        // occasionally exercise the prepare/cancel path first; this churns
        // the epoch/prewaiter fields while other threads are committing
        if((rng & 3u) == 0u) {
          notifier->prepare_wait(i);
          notifier->cancel_wait(i);
        }

        notifier->prepare_wait(i);

        // jitter between prepare_wait() and commit_wait() so that threads
        // interleave in the two-phase protocol
        unsigned spin = static_cast<unsigned>((rng >> 8) & 31u);
        for(unsigned s=0; s<spin; s++) {
          std::this_thread::yield();
        }

        // predicate is永 false in this test: we always park
        notifier->commit_wait(i);

        woke.fetch_add(1, std::memory_order_release);
      }
    });
  }

  unsigned round = 0;

  while(round < MAX_ROUND && clk::now() < TEST_DEADLINE) {

    ++round;
    std::fprintf(stderr, "ROUND %u\n", round);

    woke.store(0, std::memory_order_relaxed);

    // open the round
    phase.fetch_add(1, std::memory_order_release);
    phase.notify_all();

    // (1) force every thread into the committed waiter state
    if(!spin_until([&]{ return notifier->num_waiters() == N; }, TIMEOUT)) {
      fail("timeout: not all threads reached the committed waiter state "
           "(deadlock or stuck in commit_wait)");
    }
    if(woke.load(std::memory_order_acquire) != 0) {
      fail("a thread returned from commit_wait() before any notification");
    }

    // (2) hand out exactly K wakeup tokens
    unsigned K = 0;
    switch(round % 5u) {
      case 0:  K = 1;      notifier->notify_one();                 break;
      case 1:  K = 2;      notifier->notify_one();
                           notifier->notify_one();                 break;
      case 2:  K = N/2;    notifier->notify_n(K);                  break;
      case 3:  K = N-1;    notifier->notify_n(K);                  break;
      default: K = N;      notifier->notify_all();                 break;
    }

    // (3) exactly K threads must come back
    if(!spin_until([&]{ return woke.load(std::memory_order_acquire) >= K; }, TIMEOUT)) {
      std::fprintf(stderr, "  expected %u wakeups, observed %u\n",
                   K, woke.load(std::memory_order_acquire));
      fail("lost wakeup: fewer threads woke up than were notified");
    }

    // no extra thread may escape while the rest are still parked
    auto t0 = clk::now();
    while(clk::now() - t0 < std::chrono::milliseconds(2)) {
      if(woke.load(std::memory_order_acquire) > K) {
        std::fprintf(stderr, "  expected %u wakeups, observed %u\n",
                     K, woke.load(std::memory_order_acquire));
        fail("too many threads woke up (spurious wakeup / waiter popped twice)");
      }
      std::this_thread::yield();
    }
    if(woke.load(std::memory_order_acquire) != K) {
      fail("wrong number of wakeups observed");
    }
    if(K < N && notifier->num_waiters() != (N - K)) {
      std::fprintf(stderr, "  expected %u remaining waiters, observed %zu\n",
                   N - K, notifier->num_waiters());
      fail("unexpected number of committed waiters after partial notify");
    }

    // (4) release the remaining waiters
    if(K < N) {
      notifier->notify_all();
      if(!spin_until([&]{ return woke.load(std::memory_order_acquire) >= N; }, TIMEOUT)) {
        std::fprintf(stderr, "  expected %u wakeups, observed %u\n",
                     N, woke.load(std::memory_order_acquire));
        fail("lost wakeup: notify_all() failed to release all committed waiters");
      }
      if(woke.load(std::memory_order_acquire) != N) {
        fail("more wakeups than threads after notify_all()");
      }
    }

    if(notifier->num_waiters() != 0) {
      fail("committed waiters remain after every thread returned");
    }
  }

  // shut the workers down
  stop.store(true, std::memory_order_release);
  phase.fetch_add(1, std::memory_order_release);
  phase.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(notifier->num_waiters() != 0) {
    fail("committed waiters remain at shutdown");
  }

  std::fprintf(stderr, "completed %u rounds with no lost wakeup\n", round);
  delete notifier;

  return 0;
}

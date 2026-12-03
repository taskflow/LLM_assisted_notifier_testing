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

int main() {
  using clock = std::chrono::steady_clock;

  // The previous test waited until num_waiters() == WAITERS before notifying.
  // That serializes the interesting part away: notify never races with
  // prepare_wait() and the predicate re-check.  This test deliberately releases
  // waiters and the notifier at the same time, using the documented
  // predicate/eventcount protocol.  A correct implementation cannot lose this
  // wakeup; a missing ordering edge can leave a waiter asleep after flag == 1
  // and notify_all() has already returned.
  constexpr size_t WAITERS = 64;
  constexpr int MAX_ROUNDS = 50000;

  const auto program_deadline = clock::now() + std::chrono::seconds(23);

  tf::NonblockingNotifier notifier(WAITERS);

  std::atomic<int> phase {-1};
  std::atomic<int> start {-1};
  std::atomic<int> notified {-1};
  std::atomic<int> flag {0};

  std::atomic<size_t> arrived {0};
  std::atomic<size_t> done {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> waiters;
  waiters.reserve(WAITERS);

  for(size_t wid = 0; wid < WAITERS; ++wid) {
    waiters.emplace_back([&, wid] {
      for(int round = 0; ; ++round) {
        while(phase.load(std::memory_order_acquire) < round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // Initial predicate check.  The main thread reset flag before publishing
        // this phase, so seeing it set here would mean the round protocol itself
        // has been violated.
        if(flag.load(std::memory_order_relaxed) != 0) {
          fail("predicate was set before waiter armed itself");
        }

        arrived.fetch_add(1, std::memory_order_acq_rel);

        while(start.load(std::memory_order_acquire) < round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        notifier.prepare_wait(wid);

        // The notifier thread races this relaxed load with:
        //
        //   flag.store(1, relaxed);
        //   notifier.notify_all();
        //
        // With the required notifier barriers, either this load observes flag
        // and we cancel, or notify_all observes our prewait/committed waiter and
        // wakes us.  If both sides miss each other, commit_wait can sleep
        // forever despite flag == 1 and notify_all having returned.
        if(flag.load(std::memory_order_relaxed) == 0) {
          notifier.commit_wait(wid);
        }
        else {
          notifier.cancel_wait(wid);
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  std::thread notifier_thread([&] {
    for(int round = 0; ; ++round) {
      while(start.load(std::memory_order_acquire) < round) {
        if(stop.load(std::memory_order_acquire)) {
          return;
        }
        std::this_thread::yield();
      }

      if(stop.load(std::memory_order_acquire)) {
        return;
      }

      flag.store(1, std::memory_order_relaxed);
      notifier.notify_all();
      notified.store(round, std::memory_order_release);
    }
  });

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(clock::now() + std::chrono::seconds(3) >= program_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    arrived.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);
    flag.store(0, std::memory_order_relaxed);

    phase.store(round, std::memory_order_release);

    auto deadline = clock::now() + std::chrono::seconds(2);

    while(arrived.load(std::memory_order_acquire) != WAITERS) {
      if(clock::now() > deadline) {
        fail("timeout waiting for waiters to arm");
      }
      std::this_thread::yield();
    }

    // Release both the waiters and the notifier thread.  This is the race the
    // old test avoided by waiting for every waiter to become fully parked.
    start.store(round, std::memory_order_release);

    deadline = clock::now() + std::chrono::seconds(2);

    while(done.load(std::memory_order_acquire) != WAITERS) {
      if(clock::now() > deadline) {
        if(notified.load(std::memory_order_acquire) == round &&
           flag.load(std::memory_order_relaxed) == 1) {
          fail("lost wakeup: notify_all returned but at least one waiter remained asleep");
        }
        fail("timeout waiting for waiters to finish round");
      }
      std::this_thread::yield();
    }

    while(notified.load(std::memory_order_acquire) != round) {
      if(clock::now() > deadline) {
        fail("timeout waiting for notifier thread to finish round");
      }
      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 0) {
      fail("waiters remain registered after all waiters reported completion");
    }
  }

  stop.store(true, std::memory_order_release);
  phase.store(1000000000, std::memory_order_release);
  start.store(1000000000, std::memory_order_release);

  notifier_thread.join();

  for(auto& t : waiters) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("waiters remain at shutdown");
  }

  return 0;
}

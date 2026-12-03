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

namespace {

using Clock = std::chrono::steady_clock;

constexpr unsigned NUM_WAITERS = 32;
constexpr unsigned ROUNDS = 1000;

template <typename Pred>
void wait_or_fail(Pred&& pred, Clock::time_point deadline, const char* why) {
  unsigned spins = 0;
  while(!pred()) {
    if(Clock::now() >= deadline) {
      fail(why);
    }
    if(spins++ < 1000) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
}

void run_round(unsigned round) {

  tf::AtomicNotifier notifier(NUM_WAITERS);

  std::atomic<unsigned> go {0};
  std::atomic<unsigned> committed {0};
  std::atomic<unsigned> awakened {0};
  std::atomic<unsigned> finished {0};

  std::vector<std::atomic<unsigned>> woke_once(NUM_WAITERS);
  for(auto& x : woke_once) {
    x.store(0, std::memory_order_relaxed);
  }

  std::vector<std::thread> threads;
  threads.reserve(NUM_WAITERS);

  for(unsigned i=0; i<NUM_WAITERS; ++i) {
    threads.emplace_back([&, i] {
      while(go.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(i);

      // From the test's point of view, this waiter is now committed:
      // it has incremented the notifier waiter count and is about to
      // enter commit_wait.  The main thread will not notify until every
      // waiter has reached this state.
      committed.fetch_add(1, std::memory_order_release);

      notifier.commit_wait(i);

      if(woke_once[i].fetch_add(1, std::memory_order_acq_rel) != 0) {
        fail("a waiter returned from commit_wait more than once");
      }

      awakened.fetch_add(1, std::memory_order_acq_rel);
      finished.fetch_add(1, std::memory_order_acq_rel);
    });
  }

  go.store(1, std::memory_order_release);

  wait_or_fail([&] {
    if(awakened.load(std::memory_order_acquire) != 0) {
      fail("waiter woke before any notification");
    }
    return committed.load(std::memory_order_acquire) == NUM_WAITERS &&
           notifier.num_waiters() == NUM_WAITERS;
  }, Clock::now() + std::chrono::seconds(2),
     "not all threads reached the committed waiter state");

  if(awakened.load(std::memory_order_acquire) != 0) {
    fail("waiter woke before notify");
  }

  // Some rounds notify immediately after all waiters are committed, stressing
  // the race where a waiter is between the commit_wait load and the atomic wait.
  // Other rounds briefly settle so that waiters are very likely parked, stressing
  // the actual wakeup path.  Both cases are valid for a correct notifier.
  if((round & 2u) != 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));

    if(awakened.load(std::memory_order_acquire) != 0) {
      fail("waiter woke before notify after settling");
    }
    if(notifier.num_waiters() != NUM_WAITERS) {
      fail("waiter count changed before notify");
    }
  }

  if((round & 1u) == 0) {
    notifier.notify_all();
  }
  else {
    for(unsigned i=0; i<NUM_WAITERS; ++i) {
      notifier.notify_one();
    }
  }

  wait_or_fail([&] {
    unsigned n = awakened.load(std::memory_order_acquire);
    if(n > NUM_WAITERS) {
      fail("too many waiters woke");
    }
    return n == NUM_WAITERS;
  }, Clock::now() + std::chrono::seconds(2),
     "lost wakeup: not all expected waiters woke");

  if(awakened.load(std::memory_order_acquire) != NUM_WAITERS) {
    fail("wrong number of waiters woke");
  }

  if(notifier.num_waiters() != 0) {
    fail("all waiters reported awake but notifier still has waiters");
  }

  wait_or_fail([&] {
    return finished.load(std::memory_order_acquire) == NUM_WAITERS;
  }, Clock::now() + std::chrono::seconds(2),
     "threads woke but did not finish");

  for(auto& t : threads) {
    t.join();
  }

  if(finished.load(std::memory_order_acquire) != NUM_WAITERS) {
    fail("wrong number of threads finished");
  }
}

}  // namespace

int main() {
  const auto stop = Clock::now() + std::chrono::seconds(23);

  for(unsigned round=1; round<=ROUNDS; ++round) {
    if(Clock::now() >= stop) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %u\n", round);
    std::fflush(stderr);

    run_round(round);
  }

  return 0;
}

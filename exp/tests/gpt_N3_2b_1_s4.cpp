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

constexpr int NUM_WAITERS = 64;
constexpr int MAX_ROUNDS  = 300;

template <typename P>
void wait_until_or_fail(P&& pred, Clock::time_point deadline, const char* why) {
  unsigned spins = 0;
  while(!pred()) {
    if(Clock::now() >= deadline) {
      fail(why);
    }
    if((++spins & 0x3f) == 0) {
      std::this_thread::yield();
    }
  }
}

void wait_exact_wakes(
  std::atomic<int>& woke,
  int expected,
  Clock::time_point deadline,
  const char* why
) {
  unsigned spins = 0;
  while(true) {
    const int w = woke.load(std::memory_order_acquire);
    if(w == expected) {
      return;
    }
    if(w > expected) {
      fail("too many threads woke");
    }
    if(Clock::now() >= deadline) {
      fail(why);
    }
    if((++spins & 0x3f) == 0) {
      std::this_thread::yield();
    }
  }
}

void require_no_extra_wakes_for(
  std::atomic<int>& woke,
  int expected,
  std::chrono::milliseconds duration
) {
  const auto end = Clock::now() + duration;
  while(Clock::now() < end) {
    const int w = woke.load(std::memory_order_acquire);
    if(w != expected) {
      fail("wrong number of threads woke");
    }
    std::this_thread::yield();
  }
}

void run_round(int round) {

  tf::NonblockingNotifier notifier(NUM_WAITERS);

  std::atomic<bool> go {false};
  std::atomic<int> ready {0};
  std::atomic<int> woke {0};

  std::vector<std::thread> threads;
  threads.reserve(NUM_WAITERS);

  for(int i=0; i<NUM_WAITERS; ++i) {
    threads.emplace_back([&, i] {
      ready.fetch_add(1, std::memory_order_release);

      while(!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(static_cast<size_t>(i));
      notifier.commit_wait(static_cast<size_t>(i));

      woke.fetch_add(1, std::memory_order_acq_rel);
    });
  }

  wait_until_or_fail(
    [&] { return ready.load(std::memory_order_acquire) == NUM_WAITERS; },
    Clock::now() + std::chrono::seconds(5),
    "threads did not start"
  );

  go.store(true, std::memory_order_release);

  // This is the important part of the test: do not notify until every thread
  // has completed commit_wait's publication path and is visibly committed.
  wait_until_or_fail(
    [&] { return notifier.num_waiters() == static_cast<size_t>(NUM_WAITERS); },
    Clock::now() + std::chrono::seconds(5),
    "not all threads reached committed waiter state"
  );

  if((round % 3) == 0) {

    notifier.notify_all();

    wait_exact_wakes(
      woke,
      NUM_WAITERS,
      Clock::now() + std::chrono::seconds(5),
      "notify_all lost a wakeup"
    );
  }
  else if((round % 3) == 1) {

    for(int i=1; i<=NUM_WAITERS; ++i) {
      notifier.notify_one();

      wait_exact_wakes(
        woke,
        i,
        Clock::now() + std::chrono::seconds(5),
        "notify_one lost a wakeup"
      );
    }
  }
  else {

    notifier.notify_one();

    wait_exact_wakes(
      woke,
      1,
      Clock::now() + std::chrono::seconds(5),
      "single notify_one lost a wakeup"
    );

    require_no_extra_wakes_for(woke, 1, std::chrono::milliseconds(2));

    notifier.notify_all();

    wait_exact_wakes(
      woke,
      NUM_WAITERS,
      Clock::now() + std::chrono::seconds(5),
      "cleanup notify_all lost a wakeup"
    );
  }

  for(auto& t : threads) {
    t.join();
  }

  const int final_woke = woke.load(std::memory_order_acquire);
  if(final_woke != NUM_WAITERS) {
    fail("final wake count was not exactly the waiter count");
  }
}

}  // namespace

int main() {

  const auto global_deadline = Clock::now() + std::chrono::seconds(20);

  for(int round=0; round<MAX_ROUNDS; ++round) {
    if(Clock::now() + std::chrono::seconds(1) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    run_round(round);
  }

  return 0;
}

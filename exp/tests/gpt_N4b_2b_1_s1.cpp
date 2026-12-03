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

using clock_type = std::chrono::steady_clock;

constexpr int NUM_WAITERS = 16;
constexpr int ROUNDS = 3000;

bool wait_until_or_timeout(const char* why,
                           const clock_type::time_point& deadline,
                           const auto& pred) {
  while(!pred()) {
    if(clock_type::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
  return true;
}

}  // namespace

int main() {
  tf::NonblockingNotifier notifier(NUM_WAITERS);

  std::atomic<int> start_round {-1};
  std::atomic<int> woke {0};
  std::atomic<int> finished {0};
  std::atomic<bool> predicate {false};

  std::vector<std::thread> threads;
  threads.reserve(NUM_WAITERS);

  for(int tid = 0; tid < NUM_WAITERS; ++tid) {
    threads.emplace_back([&, tid] {
      for(int r = 0; r < ROUNDS; ++r) {
        while(start_round.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }

        if(predicate.load(std::memory_order_acquire)) {
          fail("predicate was already true before waiter prepared");
        }

        notifier.prepare_wait(static_cast<size_t>(tid));

        if(predicate.load(std::memory_order_acquire)) {
          notifier.cancel_wait(static_cast<size_t>(tid));
          fail("predicate became true before waiter committed");
        }

        notifier.commit_wait(static_cast<size_t>(tid));

        if(!predicate.load(std::memory_order_acquire)) {
          fail("waiter returned before notification");
        }

        int n = woke.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(n > NUM_WAITERS) {
          fail("more waiters woke than exist");
        }

        finished.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto global_deadline = clock_type::now() + std::chrono::seconds(23);

  for(int r = 0; r < ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    if(clock_type::now() >= global_deadline) {
      break;
    }

    predicate.store(false, std::memory_order_release);
    woke.store(0, std::memory_order_release);
    finished.store(0, std::memory_order_release);

    start_round.store(r, std::memory_order_release);

    const auto commit_deadline = clock_type::now() + std::chrono::seconds(5);

    wait_until_or_timeout(
      "not all threads reached committed waiter state before timeout",
      commit_deadline,
      [&] {
        if(woke.load(std::memory_order_acquire) != 0 ||
           finished.load(std::memory_order_acquire) != 0) {
          fail("a waiter woke before any notification");
        }
        return notifier.num_waiters() == static_cast<size_t>(NUM_WAITERS);
      }
    );

    if(notifier.num_waiters() != static_cast<size_t>(NUM_WAITERS)) {
      fail("failed to force all threads into committed waiter state");
    }

    predicate.store(true, std::memory_order_release);

    for(int i = 0; i < NUM_WAITERS; ++i) {
      notifier.notify_one();
    }

    const auto wake_deadline = clock_type::now() + std::chrono::seconds(5);

    wait_until_or_timeout(
      "not all expected waiters woke before timeout",
      wake_deadline,
      [&] {
        int n = woke.load(std::memory_order_acquire);
        if(n > NUM_WAITERS) {
          fail("too many waiters woke");
        }
        return finished.load(std::memory_order_acquire) == NUM_WAITERS;
      }
    );

    int observed = woke.load(std::memory_order_acquire);
    if(observed != NUM_WAITERS) {
      fail("wrong number of waiters woke");
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier still reports committed waiters after all wakes");
    }
  }

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

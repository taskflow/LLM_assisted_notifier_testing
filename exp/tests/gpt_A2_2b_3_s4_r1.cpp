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
  std::setvbuf(stderr, nullptr, _IONBF, 0);

  const unsigned hc = std::thread::hardware_concurrency();
  const int WAITERS = hc >= 8 ? 96 : 64;
  const int NOTIFIERS = WAITERS;
  const int ROUNDS = 1000000;

  const auto global_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(22);

  for(int r = 1; r <= ROUNDS; ++r) {
    if(std::chrono::steady_clock::now() >= global_deadline) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    tf::AtomicNotifier notifier(WAITERS);

    std::atomic<int> ready_waiters{0};
    std::atomic<int> entering_commit{0};
    std::atomic<int> done_waiters{0};
    std::atomic<int> ready_notifiers{0};
    std::atomic<int> done_notifiers{0};

    std::atomic<bool> waiters_go{false};
    std::atomic<bool> notifiers_go{false};

    std::vector<std::thread> waiters;
    std::vector<std::thread> notifiers;

    waiters.reserve(WAITERS);
    notifiers.reserve(NOTIFIERS);

    for(int i = 0; i < NOTIFIERS; ++i) {
      notifiers.emplace_back([&] {
        ready_notifiers.fetch_add(1, std::memory_order_release);

        while(!notifiers_go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        notifier.notify_one();

        done_notifiers.fetch_add(1, std::memory_order_release);
      });
    }

    for(int i = 0; i < WAITERS; ++i) {
      waiters.emplace_back([&, i] {
        notifier.prepare_wait(static_cast<size_t>(i));

        ready_waiters.fetch_add(1, std::memory_order_release);

        while(!waiters_go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        entering_commit.fetch_add(1, std::memory_order_release);

        notifier.commit_wait(static_cast<size_t>(i));

        done_waiters.fetch_add(1, std::memory_order_release);
      });
    }

    const auto setup_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);

    while(
      ready_waiters.load(std::memory_order_acquire) < WAITERS ||
      ready_notifiers.load(std::memory_order_acquire) < NOTIFIERS
    ) {
      if(std::chrono::steady_clock::now() > setup_deadline) {
        fail("threads did not reach the round start barrier");
      }
      std::this_thread::yield();
    }

    if(notifier.num_waiters() != static_cast<size_t>(WAITERS)) {
      fail("not all waiters were registered after prepare_wait");
    }

    waiters_go.store(true, std::memory_order_release);

    const auto commit_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);

    while(entering_commit.load(std::memory_order_acquire) < WAITERS) {
      if(std::chrono::steady_clock::now() > commit_deadline) {
        fail("waiters did not enter commit_wait");
      }
      std::this_thread::yield();
    }

    // Give the waiters a short opportunity to actually block in atomic::wait.
    // The bug is a lost wake caused by notify_one waking before advancing the
    // epoch, so we want notify_one to race with already-waiting threads.
    std::this_thread::sleep_for(std::chrono::microseconds(100));

    notifiers_go.store(true, std::memory_order_release);

    const auto round_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);

    while(done_waiters.load(std::memory_order_acquire) < WAITERS) {
      if(std::chrono::steady_clock::now() > round_deadline) {
        if(done_notifiers.load(std::memory_order_acquire) < NOTIFIERS) {
          fail("notifier threads did not complete notify_one calls");
        }
        fail("one or more waiters remained blocked after one notify_one per waiter");
      }
      std::this_thread::yield();
    }

    for(auto& t : notifiers) {
      t.join();
    }

    for(auto& t : waiters) {
      t.join();
    }

    if(done_notifiers.load(std::memory_order_acquire) != NOTIFIERS) {
      fail("not all notifier threads completed");
    }

    if(done_waiters.load(std::memory_order_acquire) != WAITERS) {
      fail("not all waiter threads completed");
    }

    if(notifier.num_waiters() != 0) {
      fail("round completed with registered waiters left behind");
    }
  }

  return 0;
}

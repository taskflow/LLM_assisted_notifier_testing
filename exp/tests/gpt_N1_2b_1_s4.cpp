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

  constexpr size_t WAITERS = 32;
  constexpr int MAX_ROUNDS = 1000;

  const auto program_deadline = clock::now() + std::chrono::seconds(23);

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(clock::now() + std::chrono::seconds(3) >= program_deadline) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(WAITERS);

    std::atomic<size_t> ready {0};
    std::atomic<bool> go {false};
    std::atomic<size_t> woke {0};

    std::vector<std::thread> threads;
    threads.reserve(WAITERS);

    for(size_t i = 0; i < WAITERS; ++i) {
      threads.emplace_back([&, i] {
        ready.fetch_add(1, std::memory_order_release);

        while(!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        notifier.prepare_wait(i);
        notifier.commit_wait(i);

        size_t n = woke.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(n > WAITERS) {
          fail("more waiter threads returned than were created");
        }
      });
    }

    auto deadline = clock::now() + std::chrono::seconds(2);

    while(ready.load(std::memory_order_acquire) != WAITERS) {
      if(clock::now() > deadline) {
        fail("timeout waiting for worker threads to start");
      }
      std::this_thread::yield();
    }

    go.store(true, std::memory_order_release);

    deadline = clock::now() + std::chrono::seconds(2);

    // This is the key part of the test: do not notify until every thread has
    // completed commit_wait far enough to be counted as a committed waiter.
    while(notifier.num_waiters() != WAITERS) {
      if(woke.load(std::memory_order_acquire) != 0) {
        fail("a waiter returned before any notification");
      }
      if(clock::now() > deadline) {
        fail("timeout forcing all threads into committed waiter state");
      }
      std::this_thread::yield();
    }

    if(woke.load(std::memory_order_acquire) != 0) {
      fail("a waiter woke before notification after all waiters committed");
    }

    size_t expected = 0;
    const int mode = round % 3;

    if(mode == 0) {
      expected = WAITERS;
      notifier.notify_all();
    }
    else if(mode == 1) {
      expected = WAITERS / 2;
      notifier.notify_n(expected);
    }
    else {
      expected = WAITERS / 2;
      for(size_t i = 0; i < expected; ++i) {
        notifier.notify_one();
      }
    }

    deadline = clock::now() + std::chrono::seconds(2);

    for(;;) {
      size_t n = woke.load(std::memory_order_acquire);

      if(n > expected) {
        fail("too many waiters woke after bounded notification");
      }

      if(n == expected) {
        break;
      }

      if(clock::now() > deadline) {
        fail("timeout waiting for the expected number of waiters to wake");
      }

      std::this_thread::yield();
    }

    // Give an incorrect over-notification a chance to become visible before
    // cleanup wakes the remaining waiters.
    std::this_thread::sleep_for(std::chrono::milliseconds(1));

    if(woke.load(std::memory_order_acquire) != expected) {
      fail("notification woke a number of waiters different from expected");
    }

    const size_t remaining = WAITERS - expected;
    if(notifier.num_waiters() != remaining) {
      fail("committed waiter count after notification is not the expected remainder");
    }

    if(remaining != 0) {
      notifier.notify_all();

      deadline = clock::now() + std::chrono::seconds(2);

      while(woke.load(std::memory_order_acquire) != WAITERS) {
        if(woke.load(std::memory_order_acquire) > WAITERS) {
          fail("cleanup woke more waiters than exist");
        }

        if(clock::now() > deadline) {
          fail("timeout during cleanup notify_all; probable lost wakeup");
        }

        std::this_thread::yield();
      }
    }

    if(notifier.num_waiters() != 0) {
      fail("waiters remain after all threads reported wakeup");
    }

    for(auto& t : threads) {
      t.join();
    }

    if(woke.load(std::memory_order_acquire) != WAITERS) {
      fail("joined with an unexpected final wake count");
    }
  }

  return 0;
}

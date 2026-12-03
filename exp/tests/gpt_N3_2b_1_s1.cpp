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

  constexpr int N = 32;
  constexpr int ROUNDS = 500;

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> current_round {-1};
  std::atomic<int> released_round {-1};
  std::atomic<int> woken {0};
  std::atomic<int> done {0};

  auto wait_until = [](auto pred, std::chrono::milliseconds timeout) {
    const auto deadline = clock::now() + timeout;
    while(!pred()) {
      if(clock::now() >= deadline) {
        return false;
      }
      std::this_thread::yield();
    }
    return true;
  };

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(int tid = 0; tid < N; ++tid) {
    threads.emplace_back([&, tid] {
      for(int r = 0; r < ROUNDS; ++r) {
        while(current_round.load(std::memory_order_acquire) != r) {
          std::this_thread::yield();
        }

        // Correct two-phase wait protocol.  The second predicate check is
        // intentionally present, although the main thread does not release a
        // round until num_waiters() proves all threads are committed.
        if(released_round.load(std::memory_order_acquire) == r) {
          woken.fetch_add(1, std::memory_order_acq_rel);
          done.fetch_add(1, std::memory_order_acq_rel);
          continue;
        }

        notifier.prepare_wait(static_cast<size_t>(tid));

        if(released_round.load(std::memory_order_acquire) == r) {
          notifier.cancel_wait(static_cast<size_t>(tid));
          woken.fetch_add(1, std::memory_order_acq_rel);
          done.fetch_add(1, std::memory_order_acq_rel);
          continue;
        }

        notifier.commit_wait(static_cast<size_t>(tid));

        woken.fetch_add(1, std::memory_order_acq_rel);
        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  for(int r = 0; r < ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    woken.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);
    released_round.store(-1, std::memory_order_release);
    current_round.store(r, std::memory_order_release);

    // Requirement 1: do not notify until every thread is fully committed.
    if(!wait_until([&] {
      return notifier.num_waiters() == static_cast<size_t>(N);
    }, std::chrono::milliseconds(3000))) {
      std::fprintf(stderr, "round %d: only %zu of %d threads reached committed waiter state\n",
                   r, notifier.num_waiters(), N);
      fail("timeout waiting for all threads to become committed waiters");
    }

    if(woken.load(std::memory_order_acquire) != 0) {
      fail("a thread woke before any notification was issued");
    }

    released_round.store(r, std::memory_order_release);

    if((r % 2) == 0) {
      // notify_all must wake exactly all N committed waiters.
      notifier.notify_all();

      if(!wait_until([&] {
        int x = woken.load(std::memory_order_acquire);
        if(x > N) {
          fail("more threads woke than exist");
        }
        return x == N;
      }, std::chrono::milliseconds(3000))) {
        std::fprintf(stderr, "round %d notify_all: woke %d of %d threads\n",
                     r, woken.load(std::memory_order_acquire), N);
        fail("timeout after notify_all; likely lost wakeup");
      }
    }
    else {
      // Repeated notify_one must wake exactly one additional committed waiter
      // per call.  This catches both lost wakeups and over-wake behavior.
      for(int expected = 1; expected <= N; ++expected) {
        notifier.notify_one();

        if(!wait_until([&] {
          int x = woken.load(std::memory_order_acquire);
          if(x > expected) {
            std::fprintf(stderr,
                         "round %d notify_one #%d: expected %d wakes, observed %d\n",
                         r, expected, expected, x);
            fail("notify_one woke too many threads");
          }
          return x == expected;
        }, std::chrono::milliseconds(3000))) {
          std::fprintf(stderr,
                       "round %d notify_one #%d: expected %d wakes, observed %d\n",
                       r, expected, expected, woken.load(std::memory_order_acquire));
          fail("timeout after notify_one; likely lost wakeup");
        }
      }
    }

    if(!wait_until([&] {
      return done.load(std::memory_order_acquire) == N;
    }, std::chrono::milliseconds(3000))) {
      std::fprintf(stderr, "round %d: done=%d of %d\n",
                   r, done.load(std::memory_order_acquire), N);
      fail("timeout waiting for awakened threads to finish round");
    }

    if(woken.load(std::memory_order_acquire) != N) {
      fail("wrong final number of awakened threads in round");
    }

    if(notifier.num_waiters() != 0) {
      std::fprintf(stderr, "round %d: num_waiters after round is %zu\n",
                   r, notifier.num_waiters());
      fail("waiters remained registered after all expected wakeups");
    }
  }

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

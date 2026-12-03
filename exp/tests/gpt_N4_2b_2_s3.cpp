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

  unsigned hc = std::thread::hardware_concurrency();
  size_t waiters = 16;
  if(hc != 0) {
    waiters = static_cast<size_t>(hc) * 2;
    if(waiters < 8) {
      waiters = 8;
    }
    if(waiters > 16) {
      waiters = 16;
    }
  }

  constexpr int ROUNDS = 200;
  const auto hard_stop = clock::now() + std::chrono::seconds(22);

  for(int round = 0; round < ROUNDS; ++round) {

    if(clock::now() >= hard_stop) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(waiters);

    std::vector<std::atomic<bool>> predicate(waiters);
    std::vector<std::atomic<int>> staged(waiters);
    std::vector<std::atomic<int>> done(waiters);

    for(size_t i = 0; i < waiters; ++i) {
      predicate[i].store(false, std::memory_order_seq_cst);
      staged[i].store(0, std::memory_order_relaxed);
      done[i].store(0, std::memory_order_relaxed);
    }

    std::atomic<bool> start{false};
    std::atomic<bool> commit_gate{false};
    std::atomic<int> ready{0};

    std::vector<std::thread> threads;
    threads.reserve(waiters);

    for(size_t i = 0; i < waiters; ++i) {
      threads.emplace_back([&, i] {

        ready.fetch_add(1, std::memory_order_release);

        while(!start.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        if(predicate[i].load(std::memory_order_seq_cst)) {
          done[i].store(1, std::memory_order_release);
          return;
        }

        notifier.prepare_wait(i);

        // This is the required second predicate check.  Main will not set the
        // predicate until every waiter has completed this check and published
        // staged[i] = 1.
        if(predicate[i].load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(i);
          done[i].store(1, std::memory_order_release);
          return;
        }

        staged[i].store(1, std::memory_order_release);

        // Deliberately widen the race window: notification will happen while
        // this thread is a prewaiter but before it calls commit_wait.
        while(!commit_gate.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        notifier.commit_wait(i);

        if(!predicate[i].load(std::memory_order_seq_cst)) {
          fail("commit_wait returned while predicate was still false");
        }

        done[i].store(1, std::memory_order_release);
      });
    }

    auto setup_deadline = clock::now() + std::chrono::seconds(5);

    while(ready.load(std::memory_order_acquire) != static_cast<int>(waiters)) {
      if(clock::now() >= setup_deadline) {
        fail("worker threads did not start in time");
      }
      std::this_thread::yield();
    }

    start.store(true, std::memory_order_release);

    for(;;) {
      size_t n = 0;
      for(size_t i = 0; i < waiters; ++i) {
        n += staged[i].load(std::memory_order_acquire) == 1;
      }
      if(n == waiters) {
        break;
      }
      if(clock::now() >= setup_deadline) {
        fail("waiters did not reach the controlled pre-wait window");
      }
      std::this_thread::yield();
    }

    // All waiters are now between their second predicate check and commit_wait.
    // Set the predicates first, then notify, matching the documented protocol.
    for(size_t i = 0; i < waiters; ++i) {
      predicate[i].store(true, std::memory_order_seq_cst);
    }

    notifier.notify_all();

    // Keep the waiters out of commit_wait for a short time after notify_all has
    // consumed the prewaiter count.  A correct implementation must still make
    // commit_wait return immediately as "already notified".
    std::this_thread::sleep_for(std::chrono::microseconds(100));

    commit_gate.store(true, std::memory_order_release);

    auto wake_deadline = clock::now() + std::chrono::seconds(5);

    for(;;) {
      size_t n = 0;
      for(size_t i = 0; i < waiters; ++i) {
        n += done[i].load(std::memory_order_acquire) == 1;
      }
      if(n == waiters) {
        break;
      }
      if(clock::now() >= wake_deadline) {
        fail("lost wakeup: notified prewaiters did not return from commit_wait");
      }
      std::this_thread::yield();
    }

    for(auto& t : threads) {
      t.join();
    }
  }

  return 0;
}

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
  size_t W = hc ? static_cast<size_t>(hc) * 2 : 16;
  if(W < 8) {
    W = 8;
  }
  if(W > 64) {
    W = 64;
  }

  constexpr int MAX_ROUNDS = 1000;

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> start_round{0};
  std::atomic<int> go_round{0};
  std::atomic<int> ready{0};
  std::atomic<int> rechecked{0};
  std::atomic<int> done{0};
  std::atomic<int> tokens{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> threads;
  threads.reserve(W);

  for(size_t id = 0; id < W; ++id) {
    threads.emplace_back([&, id] {
      int seen_round = 0;

      for(;;) {
        int r = start_round.load(std::memory_order_acquire);
        while(r == seen_round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
          r = start_round.load(std::memory_order_acquire);
        }

        seen_round = r;

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        if(tokens.load(std::memory_order_acquire) == 0) {
          notifier.prepare_wait(id);
          ready.fetch_add(1, std::memory_order_acq_rel);

          // This is the required second predicate check.  The main thread
          // waits until every worker has completed this false check before
          // publishing tokens and notifying.
          if(tokens.load(std::memory_order_acquire) != 0) {
            notifier.cancel_wait(id);
          }
          else {
            rechecked.fetch_add(1, std::memory_order_acq_rel);

            while(go_round.load(std::memory_order_acquire) != r) {
              std::this_thread::yield();
            }

            notifier.commit_wait(id);
          }
        }

        int old = tokens.fetch_sub(1, std::memory_order_acq_rel);
        if(old <= 0) {
          fail("waiter returned without an available notification token");
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto test_start = clock::now();
  const auto last_round_start = test_start + std::chrono::seconds(20);

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(clock::now() >= last_round_start) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tokens.store(0, std::memory_order_release);
    ready.store(0, std::memory_order_release);
    rechecked.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);
    go_round.store(0, std::memory_order_release);

    start_round.store(round, std::memory_order_release);

    auto setup_deadline = clock::now() + std::chrono::seconds(3);

    while(rechecked.load(std::memory_order_acquire) < static_cast<int>(W)) {
      if(clock::now() > setup_deadline) {
        fail("workers did not all reach the pre-wait race window");
      }
      std::this_thread::yield();
    }

    if(ready.load(std::memory_order_acquire) != static_cast<int>(W)) {
      fail("internal test error: rechecked count exceeded ready count");
    }

    // Hold all workers in the window:
    //   prepare_wait() done, predicate rechecked false, commit_wait() not yet called.
    std::this_thread::sleep_for(std::chrono::microseconds(100));

    // Publish one token per waiter and notify once per token while every
    // waiter is still in the pre-wait state.
    tokens.store(static_cast<int>(W), std::memory_order_release);

    for(size_t i = 0; i < W; ++i) {
      notifier.notify_one();
      if((i & 7u) == 7u) {
        std::this_thread::yield();
      }
    }

    // Give the notifier calls a moment to finish before allowing commits.
    // Correct implementations should make commit_wait observe the already
    // delivered notification and return immediately.
    std::this_thread::sleep_for(std::chrono::microseconds(100));
    go_round.store(round, std::memory_order_release);

    auto done_deadline = clock::now() + std::chrono::seconds(3);

    while(done.load(std::memory_order_acquire) < static_cast<int>(W)) {
      if(clock::now() > done_deadline) {
        fail("lost wakeup: notified pre-waiters did not complete commit_wait");
      }
      std::this_thread::yield();
    }

    if(tokens.load(std::memory_order_acquire) != 0) {
      fail("not all notification tokens were consumed");
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier still reports committed waiters after the round");
    }
  }

  stop.store(true, std::memory_order_release);
  start_round.fetch_add(1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

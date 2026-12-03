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

using namespace std::chrono_literals;

template <typename P>
bool wait_until_pred(P&& pred, std::chrono::steady_clock::time_point deadline) {
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(50us);
  }
  return true;
}

int main() {
  constexpr size_t N = 64;
  constexpr int MAX_ROUNDS = 100000;

  tf::AtomicNotifier notifier(N);

  std::atomic<int> start_round {-1};
  std::atomic<int> go_commit {-1};
  std::atomic<int> notify_round {-1};

  std::atomic<int> prepared {0};
  std::atomic<int> entering_commit {0};
  std::atomic<int> notifier_done {0};
  std::atomic<int> woke {0};

  std::atomic<bool> stop {false};

  std::vector<std::thread> waiters;
  std::vector<std::thread> notifiers;

  waiters.reserve(N);
  notifiers.reserve(N);

  for(size_t tid=0; tid<N; ++tid) {
    waiters.emplace_back([&, tid] {
      for(int r=0; r<MAX_ROUNDS; ++r) {
        while(true) {
          if(stop.load()) {
            return;
          }

          int s = start_round.load();
          if(s >= r) {
            break;
          }

          start_round.wait(s);
        }

        if(stop.load()) {
          return;
        }

        if(start_round.load() != r) {
          fail("waiter skipped a round before prepare_wait");
        }

        notifier.prepare_wait(tid);

        prepared.fetch_add(1);
        prepared.notify_all();

        while(true) {
          if(stop.load()) {
            return;
          }

          int g = go_commit.load();
          if(g >= r) {
            break;
          }

          go_commit.wait(g);
        }

        if(stop.load()) {
          return;
        }

        if(go_commit.load() != r) {
          fail("waiter skipped a round before commit_wait");
        }

        entering_commit.fetch_add(1);
        entering_commit.notify_all();

        notifier.commit_wait(tid);

        woke.fetch_add(1);
        woke.notify_all();
      }
    });
  }

  for(size_t tid=0; tid<N; ++tid) {
    notifiers.emplace_back([&] {
      for(int r=0; r<MAX_ROUNDS; ++r) {
        while(true) {
          if(stop.load()) {
            return;
          }

          int n = notify_round.load();
          if(n >= r) {
            break;
          }

          notify_round.wait(n);
        }

        if(stop.load()) {
          return;
        }

        if(notify_round.load() != r) {
          fail("notifier skipped a round");
        }

        // The buggy implementation performs the wake before publishing the
        // epoch change.  Launching many notify_one calls concurrently creates
        // heavy contention on _state and greatly increases the chance that a
        // woken waiter re-enters atomic_wait before the successful CAS.
        notifier.notify_one();

        notifier_done.fetch_add(1);
        notifier_done.notify_all();
      }
    });
  }

  const auto test_begin = std::chrono::steady_clock::now();
  const auto last_round_start = test_begin + 17s;

  for(int r=0; r<MAX_ROUNDS; ++r) {
    if(std::chrono::steady_clock::now() >= last_round_start) {
      stop.store(true);

      start_round.store(MAX_ROUNDS + 1);
      go_commit.store(MAX_ROUNDS + 1);
      notify_round.store(MAX_ROUNDS + 1);

      start_round.notify_all();
      go_commit.notify_all();
      notify_round.notify_all();

      for(auto& t : waiters) {
        t.join();
      }

      for(auto& t : notifiers) {
        t.join();
      }

      if(notifier.num_waiters() != 0) {
        fail("notifier still has waiters at normal test shutdown");
      }

      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    prepared.store(0);
    entering_commit.store(0);
    notifier_done.store(0);
    woke.store(0);

    start_round.store(r);
    start_round.notify_all();

    auto deadline = std::chrono::steady_clock::now() + 2s;

    if(!wait_until_pred([&] {
      return prepared.load() == static_cast<int>(N);
    }, deadline)) {
      fail("timeout waiting for all waiters to prepare_wait");
    }

    if(notifier.num_waiters() != N) {
      std::fprintf(
        stderr,
        "waiter count after prepare_wait: expected %zu got %zu\n",
        N,
        notifier.num_waiters()
      );
      fail("wrong waiter count after prepare_wait");
    }

    go_commit.store(r);
    go_commit.notify_all();

    deadline = std::chrono::steady_clock::now() + 2s;

    if(!wait_until_pred([&] {
      return entering_commit.load() == static_cast<int>(N);
    }, deadline)) {
      fail("timeout waiting for all waiters to enter commit_wait");
    }

    // Give the waiters a chance to reach the underlying atomic_wait call.
    // The target race requires a real blocked waiter to be woken before the
    // notifier publishes the epoch change.
    std::this_thread::sleep_for(1ms);

    if(woke.load() != 0) {
      fail("waiter woke before any notification");
    }

    if(notifier.num_waiters() != N) {
      std::fprintf(
        stderr,
        "committed waiter count before notify_one storm: expected %zu got %zu\n",
        N,
        notifier.num_waiters()
      );
      fail("wrong committed waiter count before notify_one storm");
    }

    // Start N concurrent notify_one operations for N committed waiters.
    // A correct implementation must not lose any of these wakeups.
    notify_round.store(r);
    notify_round.notify_all();

    deadline = std::chrono::steady_clock::now() + 2s;

    if(!wait_until_pred([&] {
      return notifier_done.load() == static_cast<int>(N);
    }, deadline)) {
      fail("timeout waiting for notifier threads to finish notify_one calls");
    }

    deadline = std::chrono::steady_clock::now() + 2s;

    if(!wait_until_pred([&] {
      return woke.load() == static_cast<int>(N);
    }, deadline)) {
      std::fprintf(
        stderr,
        "woken after notify_one storm timeout: expected %zu got %d; num_waiters=%zu\n",
        N,
        woke.load(),
        notifier.num_waiters()
      );
      fail("lost wakeup after concurrent notify_one calls");
    }

    if(notifier.num_waiters() != 0) {
      std::fprintf(
        stderr,
        "waiter count after notify_one storm: expected 0 got %zu\n",
        notifier.num_waiters()
      );
      fail("waiters remained after all waiters reported wakeup");
    }
  }

  stop.store(true);

  start_round.store(MAX_ROUNDS + 1);
  go_commit.store(MAX_ROUNDS + 1);
  notify_round.store(MAX_ROUNDS + 1);

  start_round.notify_all();
  go_commit.notify_all();
  notify_round.notify_all();

  for(auto& t : waiters) {
    t.join();
  }

  for(auto& t : notifiers) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still has waiters at test end");
  }

  return 0;
}

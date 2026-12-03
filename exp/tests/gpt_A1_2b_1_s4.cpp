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

Clock::time_point min_time(Clock::time_point a, Clock::time_point b) {
  return a < b ? a : b;
}

bool wait_at_least(std::atomic<int>& value, int expected, Clock::time_point deadline) {
  unsigned spins = 0;
  while(value.load(std::memory_order_acquire) < expected) {
    if(Clock::now() >= deadline) {
      return false;
    }
    if((++spins & 63u) == 0u) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

}  // namespace

int main() {
  constexpr int N = 32;
  constexpr int MAX_ROUNDS = 5000;

  tf::AtomicNotifier notifier(static_cast<size_t>(N));

  std::atomic<int> current_round{0};
  std::atomic<int> commit_round{0};

  std::atomic<int> ready{0};
  std::atomic<int> entered_commit{0};
  std::atomic<int> woken{0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(int i = 0; i < N; ++i) {
    threads.emplace_back([&, i] {
      int last_round = 0;

      for(;;) {
        int r = current_round.load(std::memory_order_acquire);
        while(r == last_round) {
          current_round.wait(r, std::memory_order_relaxed);
          r = current_round.load(std::memory_order_acquire);
        }

        if(r < 0) {
          return;
        }

        last_round = r;

        notifier.prepare_wait(static_cast<size_t>(i));

        ready.fetch_add(1, std::memory_order_release);
        ready.notify_one();

        int cr = commit_round.load(std::memory_order_acquire);
        while(cr < r) {
          commit_round.wait(cr, std::memory_order_relaxed);
          cr = commit_round.load(std::memory_order_acquire);
        }

        if(cr != r) {
          fail("commit barrier skipped a round");
        }

        entered_commit.fetch_add(1, std::memory_order_release);
        entered_commit.notify_one();

        notifier.commit_wait(static_cast<size_t>(i));

        woken.fetch_add(1, std::memory_order_release);
        woken.notify_one();
      }
    });
  }

  const auto global_deadline = Clock::now() + std::chrono::seconds(22);
  int completed_rounds = 0;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(Clock::now() + std::chrono::seconds(3) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    ready.store(0, std::memory_order_release);
    entered_commit.store(0, std::memory_order_release);
    woken.store(0, std::memory_order_release);

    const auto round_deadline = min_time(
      Clock::now() + std::chrono::seconds(3),
      global_deadline
    );

    current_round.store(round, std::memory_order_release);
    current_round.notify_all();

    if(!wait_at_least(ready, N, round_deadline)) {
      fail("timeout waiting for all threads to prepare_wait");
    }

    if(ready.load(std::memory_order_acquire) != N) {
      fail("wrong number of prepared waiters");
    }

    if(notifier.num_waiters() != static_cast<size_t>(N)) {
      fail("notifier waiter count wrong after prepare_wait");
    }

    commit_round.store(round, std::memory_order_release);
    commit_round.notify_all();

    if(!wait_at_least(entered_commit, N, round_deadline)) {
      fail("timeout waiting for all threads to enter commit_wait");
    }

    if(entered_commit.load(std::memory_order_acquire) != N) {
      fail("wrong number of committed waiters");
    }

    if(notifier.num_waiters() != static_cast<size_t>(N)) {
      fail("notifier waiter count wrong after commit_wait entry");
    }

    for(int k = 0; k < 256; ++k) {
      if(woken.load(std::memory_order_acquire) != 0) {
        fail("waiter woke before notify_all");
      }
      std::this_thread::yield();
    }

    if(woken.load(std::memory_order_acquire) != 0) {
      fail("waiter woke before notification");
    }

    notifier.notify_all();

    if(!wait_at_least(woken, N, round_deadline)) {
      fail("timeout waiting for notified threads to wake");
    }

    if(woken.load(std::memory_order_acquire) != N) {
      fail("wrong number of threads woke after notify_all");
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier waiter count nonzero after all waiters woke");
    }

    completed_rounds = round;
  }

  current_round.store(-1, std::memory_order_release);
  current_round.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(completed_rounds == 0) {
    fail("no stress rounds completed");
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier waiter count nonzero at end of test");
  }

  return 0;
}

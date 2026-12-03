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

using clock_type = std::chrono::steady_clock;

static void wait_until_or_fail(
  const std::atomic<size_t>& v,
  size_t expected,
  clock_type::time_point deadline,
  const char* why
) {
  while(v.load(std::memory_order_acquire) != expected) {
    if(clock_type::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

int main() {
  constexpr size_t ROUNDS = 150;

  unsigned hc = std::thread::hardware_concurrency();
  size_t N = hc ? static_cast<size_t>(hc) * 2 : 16;
  if(N < 8) {
    N = 8;
  }
  if(N > 32) {
    N = 32;
  }

  for(size_t round=0; round<ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %zu\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(N);

    std::atomic<size_t> prepared {0};
    std::atomic<size_t> committing {0};
    std::atomic<size_t> woken {0};
    std::atomic<bool> release_to_commit {false};

    std::vector<std::thread> threads;
    threads.reserve(N);

    for(size_t i=0; i<N; ++i) {
      threads.emplace_back([&, i] {
        notifier.prepare_wait(i);
        prepared.fetch_add(1, std::memory_order_release);

        while(!release_to_commit.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        committing.fetch_add(1, std::memory_order_release);
        notifier.commit_wait(i);
        woken.fetch_add(1, std::memory_order_release);
      });
    }

    auto setup_deadline = clock_type::now() + std::chrono::seconds(3);

    wait_until_or_fail(
      prepared,
      N,
      setup_deadline,
      "not all threads reached prepared waiter state"
    );

    while(notifier.num_waiters() != N) {
      if(clock_type::now() >= setup_deadline) {
        fail("prepared waiter count did not reach expected value");
      }
      std::this_thread::yield();
    }

    release_to_commit.store(true, std::memory_order_release);

    wait_until_or_fail(
      committing,
      N,
      setup_deadline,
      "not all threads reached committed waiter entry point"
    );

    while(notifier.num_waiters() != N) {
      if(clock_type::now() >= setup_deadline) {
        fail("committed waiter count did not remain at expected value");
      }
      std::this_thread::yield();
    }

    auto settle_until = clock_type::now() + std::chrono::milliseconds(5);
    while(clock_type::now() < settle_until) {
      if(woken.load(std::memory_order_acquire) != 0) {
        fail("thread woke before notification");
      }
      if(notifier.num_waiters() != N) {
        fail("waiter count changed before notification");
      }
      std::this_thread::yield();
    }

    notifier.notify_all();

    auto wake_deadline = clock_type::now() + std::chrono::seconds(3);
    while(true) {
      size_t n = woken.load(std::memory_order_acquire);

      if(n > N) {
        fail("more threads woke than expected");
      }

      if(n == N) {
        break;
      }

      if(clock_type::now() >= wake_deadline) {
        fail("notify_all lost a wakeup or deadlocked");
      }

      std::this_thread::yield();
    }

    for(auto& t : threads) {
      t.join();
    }

    if(woken.load(std::memory_order_acquire) != N) {
      fail("final wake count was not exactly expected");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter count was nonzero after all threads joined");
    }
  }

  return 0;
}

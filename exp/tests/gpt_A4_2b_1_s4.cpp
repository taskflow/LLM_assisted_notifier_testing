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

static void wait_until_at_least(
  const std::atomic<int>& v,
  int target,
  std::chrono::steady_clock::time_point deadline,
  const char* why
) {
  while(v.load(std::memory_order_acquire) < target) {
    if(std::chrono::steady_clock::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

static void run_round(int round, size_t N) {

  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  tf::AtomicNotifier notifier(N);

  std::atomic<int> prepared {0};
  std::atomic<int> committed {0};
  std::atomic<int> woke {0};
  std::atomic<bool> go {false};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t i=0; i<N; ++i) {
    threads.emplace_back([&, i] {
      notifier.prepare_wait(i);

      prepared.fetch_add(1, std::memory_order_release);

      while(!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      // After publishing this, the worker executes no more test-side code before
      // entering commit_wait.  The main thread waits for every worker to reach
      // this point before notifying, then gives them time to park in atomic_wait.
      committed.fetch_add(1, std::memory_order_release);

      notifier.commit_wait(i);
      notifier.cancel_wait(i);

      woke.fetch_add(1, std::memory_order_release);
    });
  }

  auto now = std::chrono::steady_clock::now();

  wait_until_at_least(
    prepared,
    static_cast<int>(N),
    now + 3s,
    "not all waiters reached prepare_wait"
  );

  if(notifier.num_waiters() != N) {
    fail("prepared waiter count is not the expected value");
  }

  go.store(true, std::memory_order_release);

  wait_until_at_least(
    committed,
    static_cast<int>(N),
    std::chrono::steady_clock::now() + 3s,
    "not all waiters reached committed state"
  );

  // Let the just-committed waiters actually block in atomic_wait.  This avoids
  // testing the benign case where a waiter observes the epoch change before it
  // has started waiting.
  std::this_thread::sleep_for(10ms);

  if(woke.load(std::memory_order_acquire) != 0) {
    fail("a waiter woke before notification");
  }

  const int expected_first_wakes = 1;

  notifier.notify_one();

  bool saw_expected = false;
  auto expected_since = std::chrono::steady_clock::time_point{};
  auto first_deadline = std::chrono::steady_clock::now() + 750ms;

  while(true) {
    int c = woke.load(std::memory_order_acquire);

    if(c > expected_first_wakes) {
      fail("notify_one woke too many waiters");
    }

    if(c == expected_first_wakes) {
      if(!saw_expected) {
        saw_expected = true;
        expected_since = std::chrono::steady_clock::now();
      }

      // Keep watching briefly; an over-woken thread may run slightly later.
      if(std::chrono::steady_clock::now() - expected_since >= 10ms) {
        break;
      }
    }

    if(std::chrono::steady_clock::now() >= first_deadline) {
      fail("notify_one woke too few waiters; possible lost wakeup");
    }

    std::this_thread::yield();
  }

  notifier.notify_all();

  auto all_deadline = std::chrono::steady_clock::now() + 750ms;

  while(true) {
    int c = woke.load(std::memory_order_acquire);

    if(c > static_cast<int>(N)) {
      fail("more waiters woke than were created");
    }

    if(c == static_cast<int>(N)) {
      break;
    }

    if(std::chrono::steady_clock::now() >= all_deadline) {
      fail("notify_all did not wake all remaining waiters; possible deadlock");
    }

    std::this_thread::yield();
  }

  for(auto& t : threads) {
    t.join();
  }

  if(woke.load(std::memory_order_acquire) != static_cast<int>(N)) {
    fail("final wake count is not exactly the expected value");
  }

  if(notifier.num_waiters() != 0) {
    fail("waiter count was not restored to zero");
  }
}

int main() {

  unsigned hc = std::thread::hardware_concurrency();

  size_t N = hc ? static_cast<size_t>(hc) * 2 : 8;
  if(N < 4) {
    N = 4;
  }
  if(N > 16) {
    N = 16;
  }

  const auto stop = std::chrono::steady_clock::now() + 20s;
  const int max_rounds = 100000;

  for(int round=0; round<max_rounds; ++round) {
    if(std::chrono::steady_clock::now() >= stop) {
      break;
    }
    run_round(round, N);
  }

  return 0;
}

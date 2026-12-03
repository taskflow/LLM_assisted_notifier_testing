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

using Clock = std::chrono::steady_clock;

template <typename Pred>
void wait_until_or_fail(Clock::time_point deadline, Pred pred, const char* why) {
  unsigned spins = 0;
  while(!pred()) {
    if(Clock::now() >= deadline) {
      fail(why);
    }
    if((++spins & 63u) == 0u) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    else {
      std::this_thread::yield();
    }
  }
}

void run_round(int round) {
  constexpr size_t W = 16;

  // Size is W+1 so notify_n(W) must take the notify_one loop path rather than
  // degenerating to notify_all.
  tf::AtomicNotifier notifier(W + 1);

  std::atomic<size_t> prepared {0};
  std::atomic<size_t> committing {0};
  std::atomic<size_t> woke {0};
  std::atomic<bool> go {false};

  std::vector<std::thread> threads;
  threads.reserve(W);

  for(size_t i=0; i<W; ++i) {
    threads.emplace_back([&, i] {
      notifier.prepare_wait(i);
      prepared.fetch_add(1, std::memory_order_seq_cst);

      while(!go.load(std::memory_order_seq_cst)) {
        std::this_thread::yield();
      }

      // This is the last instruction in the test before entering commit_wait.
      committing.fetch_add(1, std::memory_order_seq_cst);
      notifier.commit_wait(i);

      const auto old = woke.fetch_add(1, std::memory_order_seq_cst);
      if(old >= W) {
        fail("more wakeups than waiter threads");
      }
    });
  }

  wait_until_or_fail(
    Clock::now() + std::chrono::seconds(2),
    [&] { return prepared.load(std::memory_order_seq_cst) == W; },
    "not all threads reached prepared waiter state"
  );

  if(notifier.num_waiters() != W) {
    fail("prepared waiter count is wrong");
  }

  go.store(true, std::memory_order_seq_cst);

  wait_until_or_fail(
    Clock::now() + std::chrono::seconds(2),
    [&] { return committing.load(std::memory_order_seq_cst) == W; },
    "not all threads reached committed waiter entry point"
  );

  // Give every thread that has passed the committed-entry marker time to execute
  // the immediately following commit_wait call and park in the atomic wait.
  std::this_thread::sleep_for(std::chrono::milliseconds(5));

  if(woke.load(std::memory_order_seq_cst) != 0) {
    fail("a waiter woke before notification");
  }

  if(notifier.num_waiters() != W) {
    fail("waiter count changed before notification");
  }

  if((round & 1) == 0) {
    notifier.notify_all();
  }
  else {
    notifier.notify_n(W);
  }

  wait_until_or_fail(
    Clock::now() + std::chrono::seconds(2),
    [&] {
      const auto n = woke.load(std::memory_order_seq_cst);
      if(n > W) {
        fail("too many threads woke");
      }
      return n == W;
    },
    "lost wakeup: not all expected threads woke"
  );

  for(auto& t : threads) {
    t.join();
  }

  if(woke.load(std::memory_order_seq_cst) != W) {
    fail("wrong final wakeup count");
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still has waiters after all threads joined");
  }
}

int main() {
  const auto stop = Clock::now() + std::chrono::seconds(21);
  constexpr int MAX_ROUNDS = 100000;

  for(int r=0; r<MAX_ROUNDS; ++r) {
    if(Clock::now() >= stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    run_round(r);
  }

  return 0;
}

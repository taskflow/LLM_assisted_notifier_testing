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

static bool wait_for_count_at_least(
  std::atomic<int>& counter,
  int expected,
  Clock::time_point deadline
) {
  while(counter.load(std::memory_order_seq_cst) < expected) {
    if(Clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

static void run_round(int round) {
  constexpr int N = 32;

  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  tf::AtomicNotifier notifier(static_cast<size_t>(N));

  std::atomic<bool> predicate {false};
  std::atomic<bool> start_commit {false};
  std::atomic<int> prepared {0};
  std::atomic<int> committing {0};
  std::atomic<int> woken {0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(int i=0; i<N; ++i) {
    threads.emplace_back([&, i] {
      if(predicate.load(std::memory_order_seq_cst)) {
        fail("predicate was set before waiter started");
      }

      notifier.prepare_wait(static_cast<size_t>(i));

      prepared.fetch_add(1, std::memory_order_seq_cst);

      while(!start_commit.load(std::memory_order_seq_cst)) {
        std::this_thread::yield();
      }

      committing.fetch_add(1, std::memory_order_seq_cst);

      notifier.commit_wait(static_cast<size_t>(i));

      if(!predicate.load(std::memory_order_seq_cst)) {
        fail("waiter returned before notification predicate was set");
      }

      int after = woken.fetch_add(1, std::memory_order_seq_cst) + 1;
      if(after > N) {
        fail("more waiters woke than expected");
      }
    });
  }

  const auto setup_deadline = Clock::now() + std::chrono::seconds(2);

  if(!wait_for_count_at_least(prepared, N, setup_deadline)) {
    fail("timeout while waiting for all threads to prepare_wait");
  }

  if(notifier.num_waiters() != static_cast<size_t>(N)) {
    fail("notifier waiter count is not the expected prepared count");
  }

  start_commit.store(true, std::memory_order_seq_cst);

  if(!wait_for_count_at_least(committing, N, setup_deadline)) {
    fail("timeout while waiting for all threads to enter committed waiter state");
  }

  // Give every thread that has announced the committed state time to execute
  // the blocking part of commit_wait before the notification is sent.
  std::this_thread::sleep_for(std::chrono::milliseconds(5));

  if(woken.load(std::memory_order_seq_cst) != 0) {
    fail("a waiter woke before notify_all");
  }

  if(notifier.num_waiters() != static_cast<size_t>(N)) {
    fail("waiter count changed before notify_all");
  }

  predicate.store(true, std::memory_order_seq_cst);
  notifier.notify_all();

  const auto wake_deadline = Clock::now() + std::chrono::seconds(2);

  if(!wait_for_count_at_least(woken, N, wake_deadline)) {
    fail("notify_all lost a wakeup or deadlocked");
  }

  for(auto& t : threads) {
    t.join();
  }

  if(woken.load(std::memory_order_seq_cst) != N) {
    fail("wrong number of waiters woke");
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier waiter count is nonzero after all waiters woke");
  }
}

int main() {
  constexpr int MAX_ROUNDS = 500;
  const auto stop_before = Clock::now() + std::chrono::seconds(21);

  for(int round=1; round<=MAX_ROUNDS; ++round) {
    if(Clock::now() + std::chrono::seconds(5) > stop_before) {
      break;
    }
    run_round(round);
  }

  return 0;
}

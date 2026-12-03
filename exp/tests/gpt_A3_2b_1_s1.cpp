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

using clock_type = std::chrono::steady_clock;

template <typename Pred>
void wait_or_fail(Pred&& pred, std::chrono::milliseconds timeout, const char* why) {
  const auto deadline = clock_type::now() + timeout;
  while(!pred()) {
    if(clock_type::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

void run_round(int round) {
  constexpr size_t N = 32;

  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  tf::AtomicNotifier notifier(N);

  std::atomic<int> started{0};
  std::atomic<int> entered_commit{0};
  std::atomic<int> woke{0};
  std::atomic<bool> go{false};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t i = 0; i < N; ++i) {
    threads.emplace_back([&, i] {
      started.fetch_add(1, std::memory_order_seq_cst);

      while(!go.load(std::memory_order_seq_cst)) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(i);

      // This is the last observable point before entering commit_wait.
      // The main thread waits for every worker to reach this point and for
      // the notifier waiter count to equal N before it notifies.
      entered_commit.fetch_add(1, std::memory_order_seq_cst);

      notifier.commit_wait(i);

      woke.fetch_add(1, std::memory_order_seq_cst);
    });
  }

  wait_or_fail(
    [&] { return started.load(std::memory_order_seq_cst) == static_cast<int>(N); },
    std::chrono::milliseconds(2000),
    "threads did not start"
  );

  go.store(true, std::memory_order_seq_cst);

  wait_or_fail(
    [&] { return entered_commit.load(std::memory_order_seq_cst) == static_cast<int>(N); },
    std::chrono::milliseconds(2000),
    "threads did not enter committed waiter path"
  );

  wait_or_fail(
    [&] { return notifier.num_waiters() == N; },
    std::chrono::milliseconds(2000),
    "notifier did not record all waiters"
  );

  // Give every thread that has passed the final observable point above time
  // to actually block inside commit_wait's atomic wait.  This is important:
  // notifying before the waiters are truly committed can mask lost wakeups.
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  if(entered_commit.load(std::memory_order_seq_cst) != static_cast<int>(N)) {
    fail("entered waiter count changed unexpectedly");
  }

  if(notifier.num_waiters() != N) {
    fail("not all threads remained in committed waiter state before notify");
  }

  if(woke.load(std::memory_order_seq_cst) != 0) {
    fail("a waiter woke before notification");
  }

  notifier.notify_all();

  wait_or_fail(
    [&] { return woke.load(std::memory_order_seq_cst) >= static_cast<int>(N); },
    std::chrono::milliseconds(2000),
    "deadlock: notify_all did not wake all committed waiters"
  );

  if(woke.load(std::memory_order_seq_cst) != static_cast<int>(N)) {
    fail("wrong number of waiters woke after notify_all");
  }

  wait_or_fail(
    [&] { return notifier.num_waiters() == 0; },
    std::chrono::milliseconds(2000),
    "notifier waiter count did not return to zero"
  );

  for(auto& t : threads) {
    t.join();
  }

  if(woke.load(std::memory_order_seq_cst) != static_cast<int>(N)) {
    fail("wrong final wake count after joining threads");
  }

  if(notifier.num_waiters() != 0) {
    fail("waiters remained after all threads joined");
  }
}

}  // namespace

int main() {
  constexpr int MAX_ROUNDS = 300;
  const auto overall_deadline = clock_type::now() + std::chrono::seconds(20);

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(clock_type::now() >= overall_deadline) {
      break;
    }
    run_round(round);
  }

  return 0;
}

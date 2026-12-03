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

template <typename Pred>
void wait_or_fail(Pred pred, Clock::time_point deadline, const char* why) {
  unsigned spins = 0;
  while(!pred()) {
    if(Clock::now() >= deadline) {
      fail(why);
    }
    if((++spins & 0xffu) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
}

void wait_woken_exact(
  const std::atomic<int>& woken,
  int expected,
  Clock::time_point deadline,
  const char* too_few,
  const char* too_many
) {
  unsigned spins = 0;
  while(true) {
    int v = woken.load(std::memory_order_acquire);
    if(v > expected) {
      fail(too_many);
    }
    if(v == expected) {
      return;
    }
    if(Clock::now() >= deadline) {
      fail(too_few);
    }
    if((++spins & 0xffu) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
}

enum class Mode {
  NotifyOne,
  NotifyN,
  NotifyOneRepeated,
  NotifyAll
};

void run_case(Mode mode, std::size_t N) {

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> ready {0};
  std::atomic<int> woken {0};
  std::atomic<bool> start {false};
  std::atomic<bool> predicate {false};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(std::size_t i=0; i<N; ++i) {
    threads.emplace_back([&, i] {
      ready.fetch_add(1, std::memory_order_release);

      while(!start.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      if(predicate.load(std::memory_order_acquire)) {
        woken.fetch_add(1, std::memory_order_release);
        return;
      }

      notifier.prepare_wait(i);

      if(predicate.load(std::memory_order_acquire)) {
        notifier.cancel_wait(i);
        woken.fetch_add(1, std::memory_order_release);
        return;
      }

      notifier.commit_wait(i);
      woken.fetch_add(1, std::memory_order_release);
    });
  }

  wait_or_fail(
    [&] { return ready.load(std::memory_order_acquire) == static_cast<int>(N); },
    Clock::now() + std::chrono::seconds(3),
    "threads did not reach start barrier"
  );

  start.store(true, std::memory_order_release);

  // This is the key part of the test: do not notify until every worker has
  // completed commit_wait far enough to be counted as a committed waiter.
  wait_or_fail(
    [&] { return notifier.num_waiters() == N; },
    Clock::now() + std::chrono::seconds(3),
    "not all threads reached committed waiter state before notification"
  );

  std::size_t expected = 0;

  predicate.store(true, std::memory_order_seq_cst);

  switch(mode) {
    case Mode::NotifyOne:
      expected = 1;
      notifier.notify_one();
      break;

    case Mode::NotifyN:
      expected = N / 2 - 1;
      if(expected == 0) {
        expected = 1;
      }
      notifier.notify_n(expected);
      break;

    case Mode::NotifyOneRepeated:
      expected = N;
      for(std::size_t i=0; i<N; ++i) {
        notifier.notify_one();
      }
      break;

    case Mode::NotifyAll:
      expected = N;
      notifier.notify_all();
      break;
  }

  const std::size_t remaining = notifier.num_waiters();
  if(remaining != N - expected) {
    fail("notifier left the wrong number of committed waiters after notification");
  }

  wait_woken_exact(
    woken,
    static_cast<int>(expected),
    Clock::now() + std::chrono::seconds(3),
    "fewer threads woke than expected before timeout",
    "more threads woke than expected"
  );

  if(expected < N) {
    notifier.notify_all();

    wait_woken_exact(
      woken,
      static_cast<int>(N),
      Clock::now() + std::chrono::seconds(3),
      "cleanup notify_all failed to wake remaining waiters",
      "more threads woke than exist"
    );
  }

  for(auto& t : threads) {
    t.join();
  }

  if(woken.load(std::memory_order_acquire) != static_cast<int>(N)) {
    fail("final woken count was not exactly the number of threads");
  }

  if(notifier.num_waiters() != 0) {
    fail("waiters remained after all threads were joined");
  }
}

}  // namespace

int main() {

  constexpr std::size_t N = 16;
  constexpr int MAX_ROUNDS = 1000;

  const auto global_deadline = Clock::now() + std::chrono::seconds(18);

  for(int round=0; round<MAX_ROUNDS; ++round) {
    if(Clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    run_case(Mode::NotifyOne, N);
    run_case(Mode::NotifyN, N);
    run_case(Mode::NotifyOneRepeated, N);
    run_case(Mode::NotifyAll, N);
  }

  return 0;
}

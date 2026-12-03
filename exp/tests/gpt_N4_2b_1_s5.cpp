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

constexpr std::size_t WAITERS = 16;
constexpr int MAX_ROUNDS = 256;
constexpr auto GLOBAL_LIMIT = std::chrono::seconds(24);
constexpr auto PHASE_TIMEOUT = std::chrono::milliseconds(1500);

template <typename Pred>
void wait_until_or_fail(Pred&& pred, clock_type::time_point deadline, const char* why) {
  while(!pred()) {
    if(clock_type::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

void wait_awakened_exact(
  const std::atomic<std::size_t>& awakened,
  std::size_t expected,
  clock_type::time_point deadline,
  const char* timeout_why
) {
  while(true) {
    const auto n = awakened.load(std::memory_order_acquire);
    if(n == expected) {
      return;
    }
    if(n > expected) {
      fail("more threads woke than expected");
    }
    if(clock_type::now() >= deadline) {
      fail(timeout_why);
    }
    std::this_thread::yield();
  }
}

void run_round(int round, clock_type::time_point global_deadline) {
  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  tf::NonblockingNotifier notifier(WAITERS);
  std::atomic<std::size_t> awakened {0};
  std::vector<std::thread> threads;
  threads.reserve(WAITERS);

  for(std::size_t i = 0; i < WAITERS; ++i) {
    threads.emplace_back([&, i] {
      notifier.prepare_wait(i);
      notifier.commit_wait(i);
      awakened.fetch_add(1, std::memory_order_release);
    });

    const auto deadline = std::min(clock_type::now() + PHASE_TIMEOUT, global_deadline);
    wait_until_or_fail([&] {
      return notifier.num_waiters() == i + 1;
    }, deadline, "thread did not reach committed waiter state");
  }

  if(notifier.num_waiters() != WAITERS) {
    fail("not all threads are committed waiters before notification");
  }
  if(awakened.load(std::memory_order_acquire) != 0) {
    fail("thread woke before any notification");
  }

  std::size_t expected_first_wake = 0;

  switch(round % 4) {
    case 0:
      expected_first_wake = 1;
      notifier.notify_one();
      break;
    case 1:
      expected_first_wake = WAITERS / 2;
      notifier.notify_n(expected_first_wake);
      break;
    case 2:
      expected_first_wake = WAITERS - 1;
      notifier.notify_n(expected_first_wake);
      break;
    default:
      expected_first_wake = WAITERS;
      notifier.notify_all();
      break;
  }

  const auto expected_remaining_waiters = WAITERS - expected_first_wake;
  const auto remaining = notifier.num_waiters();
  if(remaining != expected_remaining_waiters) {
    fail("notification changed the committed waiter count incorrectly");
  }

  {
    const auto deadline = std::min(clock_type::now() + PHASE_TIMEOUT, global_deadline);
    wait_awakened_exact(
      awakened,
      expected_first_wake,
      deadline,
      "notified threads did not wake before timeout"
    );
  }

  if(notifier.num_waiters() != expected_remaining_waiters) {
    fail("unexpected waiter count after notified threads returned");
  }

  if(expected_first_wake < WAITERS) {
    notifier.notify_all();

    const auto deadline = std::min(clock_type::now() + PHASE_TIMEOUT, global_deadline);
    wait_until_or_fail([&] {
      const auto n = awakened.load(std::memory_order_acquire);
      if(n > WAITERS) {
        fail("more total threads woke than exist");
      }
      return n == WAITERS;
    }, deadline, "cleanup notify_all did not wake all remaining waiters");
  }

  if(notifier.num_waiters() != 0) {
    fail("waiters remained after notify_all cleanup");
  }

  for(auto& t : threads) {
    t.join();
  }

  if(awakened.load(std::memory_order_acquire) != WAITERS) {
    fail("joined with an unexpected number of awakened threads");
  }
}

}  // namespace

int main() {
  const auto global_deadline = clock_type::now() + GLOBAL_LIMIT;

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(clock_type::now() + PHASE_TIMEOUT >= global_deadline) {
      break;
    }
    run_round(round, global_deadline);
  }

  return 0;
}

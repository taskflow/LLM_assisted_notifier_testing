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

constexpr std::size_t WAITERS = 32;
constexpr int MAX_ROUNDS = 256;
constexpr auto GLOBAL_LIMIT = std::chrono::seconds(24);
constexpr auto PHASE_TIMEOUT = std::chrono::milliseconds(2000);

clock_type::time_point capped_deadline(clock_type::time_point global_deadline) {
  auto d = clock_type::now() + PHASE_TIMEOUT;
  return global_deadline < d ? global_deadline : d;
}

template <typename Pred>
void wait_until_or_fail(Pred&& pred, clock_type::time_point deadline, const char* why) {
  while(!pred()) {
    if(clock_type::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

void wait_done_exact(
  const std::atomic<std::size_t>& done,
  std::size_t expected,
  clock_type::time_point deadline,
  const char* why
) {
  while(true) {
    const auto n = done.load(std::memory_order_acquire);
    if(n == expected) {
      return;
    }
    if(n > expected) {
      fail("more threads returned from commit_wait than expected");
    }
    if(clock_type::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

void run_round(int round, clock_type::time_point global_deadline) {
  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  tf::NonblockingNotifier notifier(WAITERS);

  std::atomic<std::size_t> prepared {0};
  std::atomic<std::size_t> done {0};
  std::atomic<bool> release_to_commit {false};

  std::vector<std::thread> threads;
  threads.reserve(WAITERS);

  for(std::size_t i = 0; i < WAITERS; ++i) {
    threads.emplace_back([&, i] {
      notifier.prepare_wait(i);

      prepared.fetch_add(1, std::memory_order_release);

      while(!release_to_commit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      notifier.commit_wait(i);

      done.fetch_add(1, std::memory_order_release);
    });
  }

  wait_until_or_fail(
    [&] {
      return prepared.load(std::memory_order_acquire) == WAITERS;
    },
    capped_deadline(global_deadline),
    "not all threads reached the pre-wait state"
  );

  if(notifier.num_waiters() != 0) {
    fail("a thread committed before the commit gate was opened");
  }

  std::size_t initially_notified = 0;

  switch(round % 4) {
    case 0:
      initially_notified = WAITERS;
      notifier.notify_all();
      break;

    case 1:
      initially_notified = 1;
      notifier.notify_one();
      break;

    case 2:
      initially_notified = WAITERS / 2;
      notifier.notify_n(initially_notified);
      break;

    default:
      initially_notified = WAITERS - 1;
      notifier.notify_n(initially_notified);
      break;
  }

  if(notifier.num_waiters() != 0) {
    fail("notifying pre-waiters incorrectly created committed waiters");
  }

  release_to_commit.store(true, std::memory_order_release);

  if(initially_notified == WAITERS) {
    wait_done_exact(
      done,
      WAITERS,
      capped_deadline(global_deadline),
      "threads notified while pre-waiting did not return from commit_wait"
    );

    if(notifier.num_waiters() != 0) {
      fail("waiters remained after pre-wait notify_all");
    }
  }
  else {
    const std::size_t remaining = WAITERS - initially_notified;

    wait_until_or_fail(
      [&] {
        const auto n = done.load(std::memory_order_acquire);
        if(n > initially_notified) {
          fail("unnotified pre-waiter returned before cleanup notification");
        }
        return n == initially_notified && notifier.num_waiters() == remaining;
      },
      capped_deadline(global_deadline),
      "pre-wait notify_one/notify_n did not release exactly the notified waiters"
    );

    notifier.notify_all();

    wait_done_exact(
      done,
      WAITERS,
      capped_deadline(global_deadline),
      "cleanup notify_all did not release remaining waiters"
    );

    if(notifier.num_waiters() != 0) {
      fail("waiters remained after cleanup notify_all");
    }
  }

  for(auto& t : threads) {
    t.join();
  }

  if(done.load(std::memory_order_acquire) != WAITERS) {
    fail("joined with an unexpected number of returned waiters");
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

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
bool wait_until(Pred pred, Clock::time_point deadline) {
  while (!pred()) {
    if (Clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
  return true;
}

[[noreturn]] void fail_round(int round, const char* why) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), "round %d: %s", round, why);
  fail(buf);
}

void run_round(int round) {
  constexpr size_t N = 32;

  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> turn {-1};
  std::atomic<size_t> woke {0};

  std::vector<size_t> pos_of_wid(N);

  // Vary the waiter-id order while keeping prepare/commit strictly serialized.
  // This avoids testing prewait races here and guarantees all waiters can be
  // forced into the committed state before the first notification.
  const size_t stride = static_cast<size_t>(2 * (round % 15) + 1);  // odd, coprime with 32
  const size_t offset = static_cast<size_t>(round) & (N - 1);

  for (size_t pos = 0; pos < N; ++pos) {
    size_t wid = (offset + pos * stride) & (N - 1);
    pos_of_wid[wid] = pos;
  }

  std::vector<std::thread> threads;
  threads.reserve(N);

  for (size_t wid = 0; wid < N; ++wid) {
    threads.emplace_back([&, wid] {
      const int my_pos = static_cast<int>(pos_of_wid[wid]);

      while (turn.load(std::memory_order_acquire) < my_pos) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(wid);
      notifier.commit_wait(wid);

      size_t n = woke.fetch_add(1, std::memory_order_seq_cst) + 1;
      if (n > N) {
        fail("wake count exceeded number of waiters");
      }
    });
  }

  auto commit_deadline = Clock::now() + std::chrono::seconds(4);

  for (size_t pos = 0; pos < N; ++pos) {
    turn.store(static_cast<int>(pos), std::memory_order_release);

    const size_t expected_committed = pos + 1;
    if (!wait_until([&] {
          return notifier.num_waiters() == expected_committed;
        }, commit_deadline)) {
      fail_round(round, "timeout while forcing waiters into committed state");
    }

    if (woke.load(std::memory_order_seq_cst) != 0) {
      fail_round(round, "a waiter woke before any notification");
    }
  }

  if (notifier.num_waiters() != N) {
    fail_round(round, "not all waiters are committed before notification");
  }

  const int mode = round % 4;
  size_t expected_first_wakes = 0;

  if (mode == 0) {
    expected_first_wakes = 1;
    notifier.notify_one();
  }
  else if (mode == 1) {
    expected_first_wakes = N / 2;
    notifier.notify_n(expected_first_wakes);
  }
  else if (mode == 2) {
    expected_first_wakes = N - 1;
    notifier.notify_n(expected_first_wakes);
  }
  else {
    expected_first_wakes = N;
    notifier.notify_all();
  }

  const size_t expected_remaining_waiters = N - expected_first_wakes;
  const size_t actual_remaining_waiters = notifier.num_waiters();

  if (actual_remaining_waiters != expected_remaining_waiters) {
    char buf[256];
    std::snprintf(
      buf,
      sizeof(buf),
      "wrong committed-waiter count after first notification: expected %zu remaining, got %zu",
      expected_remaining_waiters,
      actual_remaining_waiters
    );
    fail_round(round, buf);
  }

  auto wake_deadline = Clock::now() + std::chrono::seconds(3);

  if (!wait_until([&] {
        return woke.load(std::memory_order_seq_cst) >= expected_first_wakes;
      }, wake_deadline)) {
    fail_round(round, "timeout waiting for expected first-notification wakeups");
  }

  if (woke.load(std::memory_order_seq_cst) != expected_first_wakes) {
    char buf[256];
    std::snprintf(
      buf,
      sizeof(buf),
      "wrong wake count after first notification: expected %zu, got %zu",
      expected_first_wakes,
      woke.load(std::memory_order_seq_cst)
    );
    fail_round(round, buf);
  }

  if (expected_first_wakes < N) {
    notifier.notify_all();

    if (notifier.num_waiters() != 0) {
      fail_round(round, "notify_all cleanup did not clear all committed waiters");
    }

    auto cleanup_deadline = Clock::now() + std::chrono::seconds(3);

    if (!wait_until([&] {
          return woke.load(std::memory_order_seq_cst) == N;
        }, cleanup_deadline)) {
      fail_round(round, "timeout during cleanup notify_all");
    }
  }

  if (woke.load(std::memory_order_seq_cst) != N) {
    fail_round(round, "final wake count is not equal to total waiter count");
  }

  for (auto& t : threads) {
    t.join();
  }
}

}  // namespace

int main() {
  const auto stop = Clock::now() + std::chrono::seconds(12);

  for (int round = 0; round < 1000; ++round) {
    if (Clock::now() >= stop) {
      break;
    }
    run_round(round);
  }

  return 0;
}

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

#include <cstdint>

namespace {

using clock_type = std::chrono::steady_clock;

inline void polite_spin(unsigned& k) {
  ++k;
  if ((k & 0x3ffu) == 0) {
    std::this_thread::yield();
  }
}

// This is used only as a timing aid to make the notification land as close as
// possible after the waiter has been pushed onto the committed-waiter stack.
// Failure is never reported merely from observing this value.
inline std::atomic<uint64_t>& raw_state(tf::NonblockingNotifier& n) {
  return *reinterpret_cast<std::atomic<uint64_t>*>(&n);
}

inline bool stack_nonempty(tf::NonblockingNotifier& n) {
  const uint64_t s = raw_state(n).load(std::memory_order_acquire);
  return (s & tf::NonblockingNotifier::STACK_MASK) != tf::NonblockingNotifier::STACK_MASK;
}

}  // namespace

int main() {

  constexpr int MAX_ROUNDS = 200000;
  constexpr auto GLOBAL_LIMIT = std::chrono::seconds(23);
  constexpr auto STACK_POLL_LIMIT = std::chrono::milliseconds(2);
  constexpr auto WAKE_LIMIT = std::chrono::milliseconds(500);

  tf::NonblockingNotifier notifier(1);

  std::atomic<bool> stop{false};
  std::atomic<bool> predicate{false};

  std::atomic<int> start_round{0};
  std::atomic<int> checked_round{0};
  std::atomic<int> commit_round{0};
  std::atomic<int> done_round{0};

  std::thread waiter([&] {
    for (int r = 1; ; ++r) {

      unsigned spin = 0;
      while (!stop.load(std::memory_order_acquire) &&
             start_round.load(std::memory_order_acquire) < r) {
        polite_spin(spin);
      }

      if (stop.load(std::memory_order_acquire)) {
        return;
      }

      notifier.prepare_wait(0);

      if (predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        done_round.store(r, std::memory_order_release);
        continue;
      }

      // The waiter has performed the required second predicate check and found
      // it false. The main thread will now set the predicate true before
      // letting this thread enter commit_wait.
      checked_round.store(r, std::memory_order_seq_cst);

      spin = 0;
      while (!stop.load(std::memory_order_acquire) &&
             commit_round.load(std::memory_order_acquire) < r) {
        polite_spin(spin);
      }

      if (stop.load(std::memory_order_acquire)) {
        notifier.cancel_wait(0);
        return;
      }

      notifier.commit_wait(0);

      if (!predicate.load(std::memory_order_seq_cst)) {
        fail("commit_wait returned while predicate was still false");
      }

      done_round.store(r, std::memory_order_release);
    }
  });

  const auto global_deadline = clock_type::now() + GLOBAL_LIMIT;

  int r = 1;
  for (; r <= MAX_ROUNDS; ++r) {

    if (clock_type::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    predicate.store(false, std::memory_order_seq_cst);

    start_round.store(r, std::memory_order_release);

    unsigned spin = 0;
    while (checked_round.load(std::memory_order_seq_cst) < r) {
      if (clock_type::now() >= global_deadline) {
        stop.store(true, std::memory_order_release);
        if (waiter.joinable()) {
          waiter.join();
        }
        return 0;
      }
      polite_spin(spin);
    }

    // Make the predicate true before the waiter enters commit_wait, then wait
    // until it has become a committed waiter and notify immediately.
    predicate.store(true, std::memory_order_seq_cst);
    commit_round.store(r, std::memory_order_release);

    bool saw_committed_stack = false;
    const auto poll_deadline = clock_type::now() + STACK_POLL_LIMIT;
    spin = 0;
    while (clock_type::now() < poll_deadline) {
      if (stack_nonempty(notifier)) {
        saw_committed_stack = true;
        break;
      }
      polite_spin(spin);
    }

    if (saw_committed_stack) {
      notifier.notify_one();
    }
    else {
      // Cleanup path for unusual scheduling delays. This round is less targeted,
      // but should still be correct.
      notifier.notify_all();
    }

    const auto wake_deadline = clock_type::now() + WAKE_LIMIT;
    spin = 0;
    while (done_round.load(std::memory_order_acquire) < r &&
           clock_type::now() < wake_deadline) {
      // Repeated notifications cannot repair the lost-wakeup bug once the
      // waiter has been popped from the stack, but they reduce the chance of
      // blaming an unrelated scheduling delay.
      if ((spin & 0x3ffu) == 0) {
        notifier.notify_all();
      }
      polite_spin(spin);
    }

    if (done_round.load(std::memory_order_acquire) < r) {
      fail("waiter did not return after predicate=true and notification");
    }
  }

  stop.store(true, std::memory_order_release);
  if (waiter.joinable()) {
    waiter.join();
  }

  return 0;
}

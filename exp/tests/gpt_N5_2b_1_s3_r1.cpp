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

// The old test waited until num_waiters() == WAITER_COUNT before notifying.
// In this implementation num_waiters() observes Waiter::kWaiting, which is set
// only inside _park(), after the waiter has already been linked into the stack.
// That synchronization accidentally avoids the vulnerable interval:
//
//   commit_wait publishes waiter in stack;
//   notifier pops/unparks it while its state is still kNotSignaled;
//   waiter then stores kWaiting and waits forever.
//
// This test instead synchronizes only up to prepare_wait(), releases all
// waiters into commit_wait(), and sends notifications while they are moving
// from pre-wait to committed/parked state.

size_t choose_waiter_count() {
  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) {
    hw = 4;
  }

  size_t n = static_cast<size_t>(hw) * 8;
  if(n < 64) {
    n = 64;
  }
  if(n > 256) {
    n = 256;
  }
  return n;
}

template <typename Pred>
void wait_until_or_fail(
  Pred&& pred,
  std::chrono::steady_clock::time_point deadline,
  const char* why
) {
  while(std::chrono::steady_clock::now() < deadline) {
    if(pred()) {
      return;
    }
    std::this_thread::yield();
  }
  if(pred()) {
    return;
  }
  fail(why);
}

void small_delay(int token) {
  static const int yields[] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    16, 24, 32, 48, 64, 96, 128, 192
  };

  const int y = yields[token & 15];
  for(int i = 0; i < y; ++i) {
    std::this_thread::yield();
  }

  const int spins = (token * 17) & 255;
  for(int i = 0; i < spins; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

size_t partial_count(size_t n, int round) {
  size_t p = n / 2;

  switch(round & 7) {
    case 0: p = n / 2; break;
    case 1: p = n / 4; break;
    case 2: p = (3 * n) / 4; break;
    case 3: p = n - 1; break;
    case 4: p = 1; break;
    case 5: p = n / 8; break;
    case 6: p = (7 * n) / 8; break;
    case 7: p = n / 2 + 1; break;
  }

  if(p == 0) {
    p = 1;
  }
  if(p >= n) {
    p = n - 1;
  }
  return p;
}

}  // namespace

int main() {
  const size_t waiter_count = choose_waiter_count();

  tf::NonblockingNotifier notifier(waiter_count);

  std::atomic<int> start_round {-1};
  std::atomic<int> commit_round {-1};
  std::atomic<int> prepared {0};
  std::atomic<int> woke {0};
  std::atomic<int> stop {0};

  std::vector<std::thread> threads;
  threads.reserve(waiter_count);

  for(size_t i = 0; i < waiter_count; ++i) {
    threads.emplace_back([&, i] {
      int seen = -1;

      for(;;) {
        int r = start_round.load(std::memory_order_acquire);
        while(r == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
          r = start_round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        seen = r;

        notifier.prepare_wait(i);
        prepared.fetch_add(1, std::memory_order_acq_rel);

        while(commit_round.load(std::memory_order_acquire) != r) {
          std::this_thread::yield();
        }

        notifier.commit_wait(i);
        woke.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto global_stop = std::chrono::steady_clock::now() + std::chrono::seconds(21);
  constexpr int MAX_ROUNDS = 200000;

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() >= global_stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_release);
    woke.store(0, std::memory_order_release);

    start_round.store(round, std::memory_order_release);

    wait_until_or_fail(
      [&] {
        if(woke.load(std::memory_order_acquire) != 0) {
          fail("a waiter woke before commit was released");
        }
        return static_cast<size_t>(prepared.load(std::memory_order_acquire)) == waiter_count;
      },
      std::chrono::steady_clock::now() + std::chrono::seconds(2),
      "timeout waiting for all waiters to reach prepare_wait"
    );

    // Release waiters into commit_wait and notify while they are racing through
    // the commit-to-park transition.  The first partial notification prevents
    // the test from simply notifying all pre-waiters too early every time.
    commit_round.store(round, std::memory_order_release);

    const size_t first = partial_count(waiter_count, round);
    notifier.notify_n(first);

    const size_t remaining = waiter_count - first;
    size_t bursts = static_cast<size_t>((round % 17) + 1);
    const size_t max_bursts = remaining / 2;
    if(bursts > max_bursts) {
      bursts = max_bursts;
    }

    for(size_t b = 0; b < bursts; ++b) {
      small_delay(round + static_cast<int>(b));
      notifier.notify_one();
    }

    small_delay(round * 3 + 1);
    notifier.notify_all();

    wait_until_or_fail(
      [&] {
        if(woke.load(std::memory_order_acquire) < 0) {
          fail("woke counter became negative");
        }

        if(static_cast<size_t>(woke.load(std::memory_order_acquire)) >= waiter_count) {
          return true;
        }

        // Harmless for a correct implementation, and useful if the first
        // notify_all arrived while some waiters were still pre-waiters.
        notifier.notify_all();
        return static_cast<size_t>(woke.load(std::memory_order_acquire)) >= waiter_count;
      },
      std::chrono::steady_clock::now() + std::chrono::seconds(2),
      "timeout waiting for all waiters to wake; likely lost wake in commit-to-park race"
    );

    wait_until_or_fail(
      [&] {
        return notifier.num_waiters() == 0;
      },
      std::chrono::steady_clock::now() + std::chrono::seconds(2),
      "notifier still reports waiters after all workers woke"
    );
  }

  stop.store(1, std::memory_order_release);
  start_round.fetch_add(1, std::memory_order_acq_rel);

  for(auto& t : threads) {
    if(t.joinable()) {
      t.join();
    }
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still reports waiters at test shutdown");
  }

  return 0;
}

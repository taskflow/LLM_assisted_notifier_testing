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

void short_timing_sweep_delay(int round) {
  // Sweep notify timing across the prepare/recheck window.  Most rounds are
  // very short; occasional yields/sleeps let already-released waiters advance
  // further into prepare_wait or commit_wait before the notify.
  unsigned x = static_cast<unsigned>(round) * 1103515245u + 12345u;
  int mode = round & 15;

  if(mode == 0) {
    return;
  }

  if(mode == 1 || mode == 5 || mode == 9) {
    std::this_thread::yield();
    return;
  }

  if(mode == 13) {
    std::this_thread::yield();
    std::this_thread::yield();
    return;
  }

  if(mode == 7) {
    std::this_thread::sleep_for(std::chrono::nanoseconds(1));
    return;
  }

  int spins = static_cast<int>((x >> 16) & 1023u);
  if(mode == 3 || mode == 11) {
    spins += 2048;
  }

  for(int i = 0; i < spins; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

}  // namespace

int main() {
  unsigned hc = std::thread::hardware_concurrency();

  // Enough waiters to multiply the race opportunity, but not so many that a
  // correct implementation is likely to trip the watchdog on a busy machine.
  size_t N = hc ? static_cast<size_t>(hc) * 2u : 16u;
  if(N < 8u) {
    N = 8u;
  }
  if(N > 32u) {
    N = 32u;
  }

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> predicate {0};
  std::atomic<int> current_round {0};
  std::atomic<int> gate {0};
  std::atomic<int> arrived {0};
  std::atomic<int> completed {0};
  std::atomic<int> stop {0};

  std::vector<std::thread> waiters;
  waiters.reserve(N);

  for(size_t wid = 0; wid < N; ++wid) {
    waiters.emplace_back([&, wid] {
      for(int r = 1; ; ++r) {
        while(current_round.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // The main thread stores predicate=0 before publishing current_round.
        // Thus this is the first, definitely-false predicate check in the
        // standard two-phase wait pattern.
        if(predicate.load(std::memory_order_relaxed) != 0) {
          fail("predicate was already true at the initial wait check");
        }

        arrived.fetch_add(1, std::memory_order_acq_rel);

        while(gate.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::atomic_signal_fence(std::memory_order_seq_cst);
        }

        notifier.prepare_wait(wid);

        // Intentionally relaxed: the notifier protocol is responsible for
        // preventing both sides from missing each other's updates.
        if(predicate.load(std::memory_order_relaxed) != 0) {
          notifier.cancel_wait(wid);
        }
        else {
          notifier.commit_wait(wid);
        }

        completed.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto test_start = std::chrono::steady_clock::now();
  const auto start_new_round_limit = test_start + std::chrono::seconds(18);
  constexpr int max_rounds = 1000000;

  for(int r = 1; r <= max_rounds; ++r) {
    if(std::chrono::steady_clock::now() >= start_new_round_limit) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    predicate.store(0, std::memory_order_relaxed);
    arrived.store(0, std::memory_order_release);
    completed.store(0, std::memory_order_release);

    current_round.store(r, std::memory_order_release);

    auto arrival_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while(arrived.load(std::memory_order_acquire) != static_cast<int>(N)) {
      if(std::chrono::steady_clock::now() > arrival_deadline) {
        fail("worker did not reach the round gate");
      }
      std::this_thread::yield();
    }

    gate.store(r, std::memory_order_release);

    short_timing_sweep_delay(r);

    // Predicate update followed by notification, as required by the notifier
    // contract.  The predicate itself is relaxed to exercise the notifier's
    // internal lost-wakeup barrier.
    predicate.store(1, std::memory_order_relaxed);
    notifier.notify_all();

    auto done_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    std::chrono::steady_clock::time_point stuck_since {};
    bool saw_stuck_waiter = false;

    while(completed.load(std::memory_order_acquire) != static_cast<int>(N)) {
      auto now = std::chrono::steady_clock::now();
      size_t nw = notifier.num_waiters();

      if(predicate.load(std::memory_order_relaxed) == 1 && nw != 0) {
        if(!saw_stuck_waiter) {
          saw_stuck_waiter = true;
          stuck_since = now;
        }
        else if(now - stuck_since > std::chrono::milliseconds(200)) {
          fail("lost wakeup: predicate is true but a committed waiter remained asleep");
        }
      }
      else {
        saw_stuck_waiter = false;
      }

      if(now > done_deadline) {
        if(notifier.num_waiters() != 0) {
          fail("lost wakeup: round timed out with committed waiters still present");
        }
        fail("round timed out without committed waiters making progress");
      }

      std::this_thread::yield();
    }
  }

  stop.store(1, std::memory_order_release);
  current_round.store(1000000000, std::memory_order_release);
  gate.store(1000000000, std::memory_order_release);

  for(auto& t : waiters) {
    t.join();
  }

  return 0;
}

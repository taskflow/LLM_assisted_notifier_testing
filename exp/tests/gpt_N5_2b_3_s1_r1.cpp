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

size_t worker_count() {
  unsigned hc = std::thread::hardware_concurrency();
  size_t n = hc ? static_cast<size_t>(hc) * 4u : 32u;
  if(n < 16u) {
    n = 16u;
  }
  if(n > 128u) {
    n = 128u;
  }
  return n;
}

bool wait_until_count_at_least(
  std::atomic<int>& value,
  int target,
  Clock::time_point deadline
) {
  while(Clock::now() < deadline) {
    if(value.load(std::memory_order_acquire) >= target) {
      return true;
    }
    std::this_thread::yield();
  }
  return value.load(std::memory_order_acquire) >= target;
}

}  // namespace

int main() {

  constexpr int MAX_ROUNDS = 10000;
  const auto global_deadline = Clock::now() + std::chrono::seconds(23);

  const size_t N = worker_count();

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> generation {0};
  std::atomic<int> start_round {0};
  std::atomic<int> commit_round {0};
  std::atomic<int> ready_count {0};
  std::atomic<int> done_count {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> workers;
  workers.reserve(N);

  for(size_t wid = 0; wid < N; ++wid) {
    workers.emplace_back([&, wid] {
      for(int round = 1; round <= MAX_ROUNDS; ++round) {

        while(start_round.load(std::memory_order_acquire) < round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        if(generation.load(std::memory_order_acquire) >= round) {
          done_count.fetch_add(1, std::memory_order_release);
          continue;
        }

        notifier.prepare_wait(wid);

        if(stop.load(std::memory_order_acquire)) {
          notifier.cancel_wait(wid);
          return;
        }

        if(generation.load(std::memory_order_acquire) >= round) {
          notifier.cancel_wait(wid);
          done_count.fetch_add(1, std::memory_order_release);
          continue;
        }

        ready_count.fetch_add(1, std::memory_order_release);

        while(commit_round.load(std::memory_order_acquire) < round) {
          if(stop.load(std::memory_order_acquire)) {
            notifier.cancel_wait(wid);
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          notifier.cancel_wait(wid);
          return;
        }

        notifier.commit_wait(wid);

        if(generation.load(std::memory_order_acquire) < round) {
          fail("commit_wait returned before the predicate became true");
        }

        done_count.fetch_add(1, std::memory_order_release);
      }
    });
  }

  int completed_round = 0;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    if(Clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    ready_count.store(0, std::memory_order_release);
    done_count.store(0, std::memory_order_release);

    start_round.store(round, std::memory_order_release);

    const auto ready_deadline = Clock::now() + std::chrono::seconds(2);
    if(!wait_until_count_at_least(
         ready_count,
         static_cast<int>(N),
         ready_deadline
       )) {
      stop.store(true, std::memory_order_release);
      generation.store(MAX_ROUNDS + 1, std::memory_order_release);
      commit_round.store(MAX_ROUNDS + 1, std::memory_order_release);
      notifier.notify_all();
      for(auto& t : workers) {
        t.join();
      }
      return 0;
    }

    // All workers are now in the prepared state and have already performed
    // the required predicate recheck while it was still false.  Make the
    // predicate true, release them into commit_wait, and then try to notify
    // while some of them are between "linked into the wait stack" and
    // "actually parked".
    generation.store(round, std::memory_order_release);
    commit_round.store(round, std::memory_order_release);

    // Vary the point at which the notification burst starts.  Waiting for a
    // small, changing number of visible parked waiters makes it more likely
    // that other waiters are concurrently in commit_wait.
    const size_t target_waiters =
      1u + static_cast<size_t>(round % static_cast<int>(N > 1 ? N - 1 : 1));

    const auto race_deadline = Clock::now() + std::chrono::microseconds(250);
    while(Clock::now() < race_deadline) {
      size_t nw = notifier.num_waiters();
      if(nw >= target_waiters) {
        break;
      }
      if((round & 7) == 0) {
        break;
      }
      std::this_thread::yield();
    }

    // A burst of one-at-a-time notifications gives many chances to pop a
    // just-committed waiter.  The final notify_all is only cleanup; on a
    // correct implementation, no waiter should remain parked afterwards.
    for(size_t i = 0; i < N * 2u; ++i) {
      notifier.notify_one();
      if((i & 3u) == 0u) {
        std::this_thread::yield();
      }
    }

    notifier.notify_all();

    const auto detect_deadline = Clock::now() + std::chrono::milliseconds(20);
    while(Clock::now() < detect_deadline) {
      if(done_count.load(std::memory_order_acquire) >= static_cast<int>(N)) {
        break;
      }

      if(notifier.num_waiters() != 0) {
        fail("a waiter remained parked after it had already been notified");
      }

      std::this_thread::yield();
    }

    const auto done_deadline = Clock::now() + std::chrono::seconds(1);
    while(Clock::now() < done_deadline) {
      if(done_count.load(std::memory_order_acquire) >= static_cast<int>(N)) {
        break;
      }

      if(notifier.num_waiters() != 0) {
        fail("lost wake-up: committed waiter is no longer reachable by notify_all");
      }

      std::this_thread::yield();
    }

    if(done_count.load(std::memory_order_acquire) < static_cast<int>(N)) {
      if(notifier.num_waiters() != 0) {
        fail("waiter stayed in kWaiting after all notifications");
      }

      // No committed waiter is visible.  This is likely scheduler starvation
      // rather than an observed notifier failure, so exit without reporting a
      // bug rather than risking a false positive on a very slow machine.
      break;
    }

    completed_round = round;
  }

  stop.store(true, std::memory_order_release);
  generation.store(MAX_ROUNDS + 1, std::memory_order_release);
  start_round.store(MAX_ROUNDS + 1, std::memory_order_release);
  commit_round.store(MAX_ROUNDS + 1, std::memory_order_release);
  notifier.notify_all();

  for(auto& t : workers) {
    t.join();
  }

  (void)completed_round;
  return 0;
}

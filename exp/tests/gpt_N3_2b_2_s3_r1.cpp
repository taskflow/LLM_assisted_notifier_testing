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

// The earlier test announced "prepared" after prepare_wait().  On common
// machines that extra atomic RMW can itself act like a strong ordering event
// and accidentally supplies the ordering the notifier is supposed to supply.
// This test only coordinates waiters before prepare_wait(), then uses timing to
// place notify_all in the prepare/recheck window.  There is deliberately no
// test-side atomic operation between prepare_wait() and the second predicate
// check.
void spin_for_us(int us) {
  auto until = clock_type::now() + std::chrono::microseconds(us);
  unsigned k = 0;
  while(clock_type::now() < until) {
    if((++k & 255u) == 0u) {
      std::this_thread::yield();
    }
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" ::: "memory");
#endif
  }
}

void widen_prepare_to_recheck_window(size_t id, int round) {
  const int extra = static_cast<int>((id * 29 + round * 17) & 191);
  spin_for_us(260 + extra);
}

}  // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  size_t N = static_cast<size_t>(hc) * 2;
  if(N < 8) {
    N = 8;
  }
  if(N > 32) {
    N = 32;
  }

  constexpr int MAX_ROUNDS = 1000000;

  auto* notifier = new tf::NonblockingNotifier(N);

  std::atomic<int> generation {0};
  std::atomic<int> round_start {-1};
  std::atomic<int> go {-1};
  std::atomic<int> ready {0};
  std::atomic<int> done {0};
  std::atomic<int> exited {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t wid = 0; wid < N; ++wid) {
    threads.emplace_back([&, wid] {
      for(int r = 0; r < MAX_ROUNDS; ++r) {

        while(!stop.load(std::memory_order_relaxed) &&
              round_start.load(std::memory_order_acquire) != r) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        // First predicate check.  The predicate access is intentionally
        // relaxed; the notifier protocol is supposed to provide the lost-wakeup
        // protection.
        if(generation.load(std::memory_order_relaxed) == r) {

          // Coordinate only before prepare_wait().  Do not publish a
          // post-prepare marker; doing so can mask the notifier bug.
          ready.fetch_add(1, std::memory_order_relaxed);

          while(!stop.load(std::memory_order_relaxed) &&
                go.load(std::memory_order_relaxed) != r) {
            std::this_thread::yield();
          }

          if(stop.load(std::memory_order_relaxed)) {
            break;
          }

          notifier->prepare_wait(wid);

          widen_prepare_to_recheck_window(wid, r);

          if(stop.load(std::memory_order_relaxed) ||
             generation.load(std::memory_order_relaxed) != r) {
            notifier->cancel_wait(wid);
          }
          else {
            notifier->commit_wait(wid);

            while(!stop.load(std::memory_order_relaxed) &&
                  generation.load(std::memory_order_relaxed) == r) {
              std::this_thread::yield();
            }
          }
        }

        done.fetch_add(1, std::memory_order_release);
      }

      exited.fetch_add(1, std::memory_order_release);
    });
  }

  const auto test_deadline = clock_type::now() + std::chrono::seconds(22);

  auto request_stop = [&] {
    stop.store(true, std::memory_order_relaxed);
    generation.store(1000000000, std::memory_order_relaxed);
    go.store(1000000000, std::memory_order_relaxed);
    round_start.store(1000000000, std::memory_order_release);

    for(int i = 0; i < 100; ++i) {
      notifier->notify_all();
      std::this_thread::yield();
    }
  };

  for(int r = 0; r < MAX_ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);

    ready.store(0, std::memory_order_relaxed);
    done.store(0, std::memory_order_relaxed);
    go.store(-1, std::memory_order_relaxed);

    generation.store(r, std::memory_order_relaxed);
    round_start.store(r, std::memory_order_release);

    while(ready.load(std::memory_order_relaxed) < static_cast<int>(N)) {
      if(clock_type::now() >= test_deadline) {
        request_stop();
        goto finish;
      }
      std::this_thread::yield();
    }

    // Release all waiters toward prepare_wait(), then notify during the
    // deliberately widened prepare/recheck interval.  The delay is varied to
    // sweep different scheduler interleavings without adding synchronization
    // after prepare_wait().
    go.store(r, std::memory_order_relaxed);

    const int delay_us = 20 + static_cast<int>((r * 11) % 180);
    spin_for_us(delay_us);

    generation.store(r + 1, std::memory_order_relaxed);
    notifier->notify_all();

    const auto notified_at = clock_type::now();
    const auto waiter_check_at = notified_at + std::chrono::milliseconds(3);

    while(done.load(std::memory_order_acquire) < static_cast<int>(N)) {
      auto now = clock_type::now();

      if(now >= waiter_check_at) {
        size_t nw = notifier->num_waiters();
        if(nw != 0) {
          static char reason[256];
          std::snprintf(
            reason,
            sizeof(reason),
            "lost wakeup in round %d: generation already advanced to %d, "
            "done=%d/%zu, committed waiters=%zu",
            r,
            generation.load(std::memory_order_relaxed),
            done.load(std::memory_order_relaxed),
            N,
            nw
          );
          fail(reason);
        }
      }

      if(now >= test_deadline) {
        request_stop();
        goto finish;
      }

      std::this_thread::yield();
    }
  }

  request_stop();

finish:
  request_stop();

  {
    auto join_deadline = clock_type::now() + std::chrono::seconds(2);
    while(exited.load(std::memory_order_acquire) < static_cast<int>(N) &&
          clock_type::now() < join_deadline) {
      notifier->notify_all();
      std::this_thread::yield();
    }
  }

  if(exited.load(std::memory_order_acquire) == static_cast<int>(N)) {
    for(auto& t : threads) {
      if(t.joinable()) {
        t.join();
      }
    }
  }
  else {
    for(auto& t : threads) {
      if(t.joinable()) {
        t.detach();
      }
    }
  }

  return 0;
}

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

bool consume_one(std::atomic<int>& tokens) noexcept {
  int v = tokens.load(std::memory_order_relaxed);
  while(v > 0) {
    if(tokens.compare_exchange_weak(
         v, v - 1,
         std::memory_order_relaxed,
         std::memory_order_relaxed)) {
      return true;
    }
  }
  return false;
}

void jitter(unsigned id, int round, int stage) {
  unsigned x = id * 1103515245u
             + static_cast<unsigned>(round) * 12345u
             + static_cast<unsigned>(stage) * 2654435761u;

  unsigned spins = 32u + (x & 255u);
  for(unsigned i = 0; i < spins; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }

  if((x & 7u) == 0u) {
    std::this_thread::yield();
  }

  if((x & 63u) == 1u) {
    std::this_thread::sleep_for(std::chrono::microseconds(1));
  }
}

}  // namespace

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 8;
  }

  unsigned N = hc * 2;
  if(N < 8) {
    N = 8;
  }
  if(N > 64) {
    N = 64;
  }

  constexpr int MAX_ROUNDS = 20000;

  tf::AtomicNotifier notifier(N);

  std::atomic<int> current_round {0};
  std::atomic<int> tokens {0};
  std::atomic<unsigned> ready {0};
  std::atomic<unsigned> done {0};
  std::atomic<bool> stopping {false};

  std::vector<std::thread> workers;
  workers.reserve(N);

  for(unsigned id = 0; id < N; ++id) {
    workers.emplace_back([&, id] {
      int last_round = 0;

      for(;;) {
        int r = 0;

        for(;;) {
          if(stopping.load(std::memory_order_acquire)) {
            return;
          }

          r = current_round.load(std::memory_order_acquire);
          if(r != last_round) {
            break;
          }

          std::atomic_signal_fence(std::memory_order_seq_cst);
          if(((id + static_cast<unsigned>(last_round)) & 15u) == 0u) {
            std::this_thread::yield();
          }
        }

        if(r < 0 || stopping.load(std::memory_order_acquire)) {
          return;
        }

        bool announced_ready = false;

        for(;;) {
          if(consume_one(tokens)) {
            break;
          }

          if(!announced_ready) {
            ready.fetch_add(1, std::memory_order_relaxed);
            announced_ready = true;
          }

          // Widen the vulnerable interval after the first failed predicate
          // check but before the waiter publishes itself in the notifier.
          jitter(id, r, 0);

          notifier.prepare_wait(id);

          // Also perturb the interval between prepare_wait and the required
          // post-prepare predicate recheck.
          jitter(id, r, 1);

          if(consume_one(tokens)) {
            notifier.cancel_wait(id);
            break;
          }

          notifier.commit_wait(id);
        }

        done.fetch_add(1, std::memory_order_release);
        last_round = r;
      }
    });
  }

  const auto test_start = std::chrono::steady_clock::now();
  const auto soft_deadline = test_start + std::chrono::seconds(22);

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(std::chrono::steady_clock::now() >= soft_deadline) {
      break;
    }

    tokens.store(0, std::memory_order_relaxed);
    ready.store(0, std::memory_order_relaxed);
    done.store(0, std::memory_order_relaxed);

    std::fprintf(stderr, "ROUND %d\n", r);

    current_round.store(r, std::memory_order_release);

    unsigned threshold;
    switch(r & 3) {
      case 0:
        threshold = 1;
        break;
      case 1:
        threshold = N / 2;
        if(threshold == 0) {
          threshold = 1;
        }
        break;
      default:
        threshold = N;
        break;
    }

    const auto ready_deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(5);

    while(ready.load(std::memory_order_relaxed) < threshold &&
          std::chrono::steady_clock::now() < ready_deadline) {
      std::atomic_signal_fence(std::memory_order_seq_cst);
      std::this_thread::yield();
    }

    // In some rounds, let most waiters reach commit_wait; in others, publish
    // immediately while many are still between the failed predicate check and
    // prepare_wait.
    if((r & 3) == 3) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    tokens.fetch_add(static_cast<int>(N), std::memory_order_relaxed);

    for(unsigned i = 0; i < N; ++i) {
      notifier.notify_one();
      if((i & 7u) == 7u) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
    }

    const auto round_deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);

    while(done.load(std::memory_order_acquire) < N &&
          std::chrono::steady_clock::now() < round_deadline) {
      std::atomic_signal_fence(std::memory_order_seq_cst);
      std::this_thread::yield();
    }

    unsigned d = done.load(std::memory_order_acquire);
    if(d != N) {
      static char msg[256];
      std::snprintf(
        msg,
        sizeof(msg),
        "lost wakeup suspected in round %d: done=%u/%u tokens=%d notifier_waiters=%zu",
        r,
        d,
        N,
        tokens.load(std::memory_order_relaxed),
        notifier.num_waiters()
      );
      fail(msg);
    }

    int remaining = tokens.load(std::memory_order_relaxed);
    if(remaining != 0) {
      static char msg[256];
      std::snprintf(
        msg,
        sizeof(msg),
        "round %d completed with %d unconsumed tokens",
        r,
        remaining
      );
      fail(msg);
    }

    if(notifier.num_waiters() != 0) {
      static char msg[256];
      std::snprintf(
        msg,
        sizeof(msg),
        "round %d completed but notifier still reports %zu waiters",
        r,
        notifier.num_waiters()
      );
      fail(msg);
    }
  }

  stopping.store(true, std::memory_order_release);
  current_round.store(-1, std::memory_order_release);
  notifier.notify_all();

  for(auto& t : workers) {
    t.join();
  }

  return 0;
}

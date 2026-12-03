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

inline void bounded_spin(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

inline uint32_t mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

}  // namespace

int main() {
  using clock = std::chrono::steady_clock;

  constexpr int N = 32;
  constexpr int MAX_ROUNDS = 2000;
  constexpr auto ROUND_TIMEOUT = std::chrono::seconds(2);
  constexpr auto TOTAL_BUDGET = std::chrono::seconds(20);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> start_round{-1};
  std::atomic<int> go_round{-1};
  std::atomic<int> prepared{0};
  std::atomic<int> notifier_ready{0};
  std::atomic<int> returned{0};
  std::atomic<int> notified{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> waiters;
  std::vector<std::thread> notifiers;

  waiters.reserve(N);
  notifiers.reserve(N);

  for(int id = 0; id < N; ++id) {
    waiters.emplace_back([&, id] {
      for(int r = 0;; ++r) {
        while(start_round.load() != r) {
          if(stop.load()) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load()) {
          return;
        }

        notifier.prepare_wait(static_cast<size_t>(id));
        prepared.fetch_add(1);

        while(go_round.load() != r) {
          std::this_thread::yield();
        }

        // Vary which side wins after the simultaneous release.  Some waiters
        // commit immediately, while others leave a wider pre-wait window.
        uint32_t m = mix32(static_cast<uint32_t>(r * 1315423911u + id * 2654435761u));
        if(m & 1u) {
          bounded_spin(m & 127u);
        }
        if(m & 2u) {
          std::this_thread::yield();
        }

        notifier.commit_wait(static_cast<size_t>(id));
        returned.fetch_add(1);
      }
    });
  }

  for(int id = 0; id < N; ++id) {
    notifiers.emplace_back([&, id] {
      for(int r = 0;; ++r) {
        while(start_round.load() != r) {
          if(stop.load()) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load()) {
          return;
        }

        notifier_ready.fetch_add(1);

        while(go_round.load() != r) {
          std::this_thread::yield();
        }

        // Complementary jitter for the notifying side.  This makes each round
        // explore a different interleaving around commit_wait/notify_one.
        uint32_t m = mix32(static_cast<uint32_t>(r * 1103515245u + id * 2246822519u));
        if(m & 4u) {
          bounded_spin((m >> 3) & 127u);
        }
        if(m & 8u) {
          std::this_thread::yield();
        }

        notifier.notify_one();
        notified.fetch_add(1);
      }
    });
  }

  const auto test_start = clock::now();

  int round = 0;
  for(; round < MAX_ROUNDS; ++round) {
    if(clock::now() - test_start > TOTAL_BUDGET) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    prepared.store(0);
    notifier_ready.store(0);
    returned.store(0);
    notified.store(0);

    const auto round_start = clock::now();

    start_round.store(round);

    while(prepared.load() != N || notifier_ready.load() != N) {
      if(clock::now() - round_start > ROUND_TIMEOUT) {
        fail("workers did not reach the simultaneous release point");
      }
      std::this_thread::yield();
    }

    // All waiters are now between prepare_wait and commit_wait.  Release both
    // committers and notifiers together so notify_one races the commit path
    // instead of being serialized before it.
    go_round.store(round);

    while(returned.load() != N || notified.load() != N) {
      if(notified.load() == N && returned.load() != N && notifier.num_waiters() != 0) {
        fail("committed waiter remained after all matching notify_one calls completed");
      }

      if(clock::now() - round_start > ROUND_TIMEOUT) {
        if(notified.load() == N && returned.load() != N) {
          fail("lost wakeup: all notifications completed but not all waiters returned");
        }
        fail("round timed out");
      }

      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter remained registered after the round completed");
    }
  }

  stop.store(true);
  start_round.store(round);
  go_round.store(round);

  for(auto& t : waiters) {
    t.join();
  }
  for(auto& t : notifiers) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("waiter remained registered at test shutdown");
  }

  return 0;
}

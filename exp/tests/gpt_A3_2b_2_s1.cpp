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

inline void spin_delay(unsigned n) {
  for(unsigned i=0; i<n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

inline unsigned main_delay_for_round(int r) {
  // Mix very small delays, powers of two, and pseudorandom delays.  This sweeps
  // the notifier store/fence/load sequence across the workers' prepare/fence/load
  // sequence instead of always notifying either too early or too late.
  unsigned x = static_cast<unsigned>(r) * 2654435761u + 1013904223u;
  switch(r & 15) {
    case 0:  return 0;
    case 1:  return 4;
    case 2:  return 16;
    case 3:  return 64;
    case 4:  return 256;
    case 5:  return 1024;
    case 6:  return 4096;
    case 7:  return 16384;
    default: return x & 32767u;
  }
}

inline unsigned worker_jitter(int r, size_t w) {
  unsigned x = static_cast<unsigned>(r) * 1103515245u
             + static_cast<unsigned>(w) * 2246822519u
             + 12345u;
  return x & 255u;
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
  if(N > 64) {
    N = 64;
  }

  constexpr int MAX_ROUNDS = 20000;
  constexpr auto RUN_BUDGET = std::chrono::seconds(19);
  constexpr auto ROUND_TIMEOUT = std::chrono::seconds(4);

  tf::AtomicNotifier notifier(N);

  std::atomic<int> start_round{0};
  std::atomic<int> predicate_round{0};
  std::atomic<int> ready_count{0};
  std::atomic<int> done_count{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t w=0; w<N; ++w) {
    threads.emplace_back([&, w] {
      for(int r=1; r<=MAX_ROUNDS; ++r) {
        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        ready_count.fetch_add(1, std::memory_order_release);

        unsigned spins = 0;
        while(start_round.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          if((++spins & 4095u) == 0) {
            std::this_thread::yield();
          }
        }

        // Spread worker arrivals slightly so that in each round at least some
        // waiters are likely to be in or near prepare_wait when notify_all runs.
        spin_delay(worker_jitter(r, w));

        // Relaxed predicate operations intentionally exercise the notifier's
        // Dekker-style seq_cst fences.
        if(predicate_round.load(std::memory_order_relaxed) != r) {
          notifier.prepare_wait(w);

          if(predicate_round.load(std::memory_order_relaxed) == r) {
            notifier.cancel_wait(w);
          }
          else {
            notifier.commit_wait(w);
          }
        }

        done_count.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto test_begin = std::chrono::steady_clock::now();

  int completed_rounds = 0;

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    if(std::chrono::steady_clock::now() - test_begin >= RUN_BUDGET) {
      break;
    }

    const int want_ready = static_cast<int>(N) * r;
    unsigned ready_spins = 0;

    while(ready_count.load(std::memory_order_acquire) < want_ready) {
      if(std::chrono::steady_clock::now() - test_begin >= RUN_BUDGET) {
        stop.store(true, std::memory_order_release);
        start_round.store(MAX_ROUNDS + 1, std::memory_order_release);
        for(auto& t : threads) {
          t.join();
        }
        return 0;
      }
      if((++ready_spins & 4095u) == 0) {
        std::this_thread::yield();
      }
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    start_round.store(r, std::memory_order_release);

    spin_delay(main_delay_for_round(r));

    predicate_round.store(r, std::memory_order_relaxed);
    notifier.notify_all();

    const int want_done = static_cast<int>(N) * r;
    const auto deadline = std::chrono::steady_clock::now() + ROUND_TIMEOUT;
    unsigned done_spins = 0;

    while(done_count.load(std::memory_order_acquire) < want_done) {
      if(std::chrono::steady_clock::now() > deadline) {
        fail("not all waiters completed after predicate=true and notify_all; possible lost wakeup");
      }
      if((++done_spins & 4095u) == 0) {
        std::this_thread::yield();
      }
    }

    completed_rounds = r;
  }

  (void)completed_rounds;

  stop.store(true, std::memory_order_release);
  start_round.store(MAX_ROUNDS + 1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

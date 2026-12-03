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

inline void cpu_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

}  // namespace

int main() {
  using clock = std::chrono::steady_clock;

  unsigned hc = std::thread::hardware_concurrency();
  size_t N = hc ? static_cast<size_t>(hc) : 8;

  if(N < 4) {
    N = 4;
  }
  if(N > 32) {
    N = 32;
  }

  constexpr int MAX_ROUNDS = 200000;
  constexpr auto GLOBAL_LIMIT = std::chrono::seconds(20);
  constexpr auto ROUND_TIMEOUT = std::chrono::seconds(3);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> current_round{-1};
  std::atomic<int> release_round{-1};
  std::atomic<int> ready_count{0};
  std::atomic<int> done_count{0};
  std::atomic<bool> predicate{false};
  std::atomic<bool> stop{false};

  std::vector<std::thread> workers;
  workers.reserve(N);

  for(size_t wid = 0; wid < N; ++wid) {
    workers.emplace_back([&, wid] {
      for(int r = 0; r < MAX_ROUNDS; ++r) {
        while(!stop.load(std::memory_order_acquire) &&
              current_round.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        if(current_round.load(std::memory_order_acquire) != r) {
          fail("worker missed a round");
        }

        if(predicate.load(std::memory_order_seq_cst)) {
          fail("predicate was true before worker entered the round");
        }

        ready_count.fetch_add(1, std::memory_order_acq_rel);

        while(!stop.load(std::memory_order_acquire) &&
              release_round.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // All workers have observed the predicate as false before this point.
        // The notifying thread is released at the same time, so notify_all races
        // with prepare_wait, the second predicate check, and commit_wait.
        notifier.prepare_wait(wid);

        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(wid);
        }
        else {
          notifier.commit_wait(wid);

          if(!predicate.load(std::memory_order_seq_cst)) {
            fail("waiter woke while predicate was still false");
          }
        }

        int v = done_count.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(v > static_cast<int>(N)) {
          fail("more workers completed than exist in the round");
        }
      }
    });
  }

  std::thread signaler([&] {
    for(int r = 0; r < MAX_ROUNDS; ++r) {
      while(!stop.load(std::memory_order_acquire) &&
            current_round.load(std::memory_order_acquire) < r) {
        std::this_thread::yield();
      }

      if(stop.load(std::memory_order_acquire)) {
        return;
      }

      if(current_round.load(std::memory_order_acquire) != r) {
        fail("signaler missed a round");
      }

      ready_count.fetch_add(1, std::memory_order_acq_rel);

      while(!stop.load(std::memory_order_acquire) &&
            release_round.load(std::memory_order_acquire) < r) {
        std::this_thread::yield();
      }

      if(stop.load(std::memory_order_acquire)) {
        return;
      }

      // Sweep several tiny timing offsets.  Some rounds notify almost
      // immediately, while others give workers a chance to reach prepare_wait
      // or commit_wait first.  This is intentionally small; a large delay would
      // recreate the over-synchronized original test.
      switch(r & 7) {
        case 0: break;
        case 1: cpu_delay(1); break;
        case 2: cpu_delay(4); break;
        case 3: cpu_delay(16); break;
        case 4: cpu_delay(64); break;
        case 5: cpu_delay(256); break;
        case 6: std::this_thread::yield(); break;
        case 7:
          cpu_delay(32);
          std::this_thread::yield();
          break;
      }

      predicate.store(true, std::memory_order_seq_cst);
      notifier.notify_all();
    }
  });

  const auto global_deadline = clock::now() + GLOBAL_LIMIT;
  int last_round = -1;

  for(int r = 0; r < MAX_ROUNDS; ++r) {
    if(clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    predicate.store(false, std::memory_order_seq_cst);
    ready_count.store(0, std::memory_order_seq_cst);
    done_count.store(0, std::memory_order_seq_cst);

    current_round.store(r, std::memory_order_release);

    {
      auto deadline = clock::now() + ROUND_TIMEOUT;

      for(;;) {
        int ready = ready_count.load(std::memory_order_acquire);

        if(ready == static_cast<int>(N + 1)) {
          break;
        }

        if(ready > static_cast<int>(N + 1)) {
          fail("too many participants became ready");
        }

        if(clock::now() > deadline) {
          fail("timeout waiting for workers/signaler to become ready");
        }

        std::this_thread::yield();
      }
    }

    // Release the workers and the signaler together.  This is the key
    // difference from the original test: notification is intentionally raced
    // against the waiter protocol instead of being delayed until all waiters
    // are fully parked.
    release_round.store(r, std::memory_order_release);

    {
      auto deadline = clock::now() + ROUND_TIMEOUT;

      for(;;) {
        int done = done_count.load(std::memory_order_acquire);

        if(done == static_cast<int>(N)) {
          break;
        }

        if(done > static_cast<int>(N)) {
          fail("too many workers completed the round");
        }

        if(clock::now() > deadline) {
          fail("timeout waiting for all workers; possible lost wakeup");
        }

        std::this_thread::yield();
      }
    }

    if(!predicate.load(std::memory_order_seq_cst)) {
      fail("predicate was false after the notification round completed");
    }

    if(notifier.num_waiters() != 0) {
      auto deadline = clock::now() + ROUND_TIMEOUT;

      while(notifier.num_waiters() != 0) {
        if(clock::now() > deadline) {
          fail("all workers completed, but notifier still reports waiters");
        }

        std::this_thread::yield();
      }
    }

    last_round = r;
  }

  stop.store(true, std::memory_order_release);
  predicate.store(true, std::memory_order_seq_cst);
  current_round.store(last_round + 1, std::memory_order_release);
  release_round.store(last_round + 1, std::memory_order_release);
  notifier.notify_all();

  signaler.join();

  for(auto& t : workers) {
    t.join();
  }

  return 0;
}

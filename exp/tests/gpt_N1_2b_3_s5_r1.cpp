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

int main() {
  using namespace std::chrono_literals;

  constexpr int WAITERS = 16;
  constexpr int ROUNDS = 2000;
  constexpr int ITERS_PER_ROUND = 32;
  constexpr int TOTAL_ITERS = ROUNDS * ITERS_PER_ROUND;

  tf::NonblockingNotifier notifier(WAITERS);

  std::atomic<bool> predicate {false};

  // start_iter is only used to safely start each attempt after predicate=false.
  // It is not the critical waiter->notifier publication.
  std::atomic<int> start_iter {0};

  // release_iter lets waiters enter commit_wait after the notifications have
  // been issued while they are still pre-waiters.
  std::atomic<int> release_iter {0};

  // done_count is used after the tested operation to safely move to the next
  // iteration.
  std::atomic<int> done_count {0};

  // Critical-window publication.  These stores/loads are intentionally relaxed:
  // using seq_cst or release/acquire here can itself supply the missing ordering
  // and hide the bug.
  std::vector<std::atomic<int>> ready(WAITERS);
  for(int i = 0; i < WAITERS; ++i) {
    ready[i].store(0, std::memory_order_relaxed);
  }

  std::atomic<bool> stop {false};

  std::vector<std::thread> threads;
  threads.reserve(WAITERS);

  for(int wid = 0; wid < WAITERS; ++wid) {
    threads.emplace_back([&, wid] {
      for(int iter = 1; iter <= TOTAL_ITERS; ++iter) {
        while(start_iter.load(std::memory_order_acquire) < iter) {
          if(stop.load(std::memory_order_relaxed)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_relaxed)) {
          return;
        }

        if(predicate.load(std::memory_order_seq_cst)) {
          fail("predicate unexpectedly true before prepare_wait");
        }

        notifier.prepare_wait(static_cast<size_t>(wid));

        // Compiler-only barrier: keeps the test's ready publication after the
        // predicate recheck without creating an inter-thread synchronization edge.
        std::atomic_signal_fence(std::memory_order_seq_cst);

        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(static_cast<size_t>(wid));
          fail("predicate became true before waiter entered target window");
        }

        std::atomic_signal_fence(std::memory_order_seq_cst);

        // Publish that this waiter is in the target window:
        // prepare_wait completed, predicate rechecked false, commit_wait not yet called.
        ready[wid].store(iter, std::memory_order_relaxed);

        while(release_iter.load(std::memory_order_relaxed) < iter) {
          if(stop.load(std::memory_order_relaxed)) {
            return;
          }
          std::this_thread::yield();
        }

        notifier.commit_wait(static_cast<size_t>(wid));

        done_count.fetch_add(1, std::memory_order_release);
      }
    });
  }

  auto global_deadline = std::chrono::steady_clock::now() + 23s;

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(int k = 0; k < ITERS_PER_ROUND; ++k) {
      int iter = round * ITERS_PER_ROUND + k + 1;

      if(std::chrono::steady_clock::now() > global_deadline) {
        stop.store(true, std::memory_order_relaxed);
        start_iter.store(TOTAL_ITERS + 1, std::memory_order_release);
        release_iter.store(TOTAL_ITERS + 1, std::memory_order_relaxed);
        for(auto& t : threads) {
          t.join();
        }
        return 0;
      }

      predicate.store(false, std::memory_order_seq_cst);
      done_count.store(0, std::memory_order_relaxed);

      start_iter.store(iter, std::memory_order_release);

      auto deadline = std::chrono::steady_clock::now() + 2s;

      for(;;) {
        bool all_ready = true;
        for(int wid = 0; wid < WAITERS; ++wid) {
          if(ready[wid].load(std::memory_order_relaxed) != iter) {
            all_ready = false;
            break;
          }
        }

        if(all_ready) {
          break;
        }

        if(std::chrono::steady_clock::now() > deadline) {
          fail("waiters did not reach prepare_wait-to-commit_wait window");
        }

        std::this_thread::yield();
      }

      // All waiters have completed prepare_wait and have rechecked the predicate
      // as false.  A correct notifier must account for these WAITERS notifications
      // while they are still pre-waiters.
      predicate.store(true, std::memory_order_seq_cst);

      for(int n = 0; n < WAITERS; ++n) {
        notifier.notify_one();

        // Perturb timing a little without adding synchronization.
        if((n & 3) == 0) {
          std::this_thread::yield();
        }
      }

      release_iter.store(iter, std::memory_order_relaxed);

      deadline = std::chrono::steady_clock::now() + 2s;

      while(done_count.load(std::memory_order_acquire) != WAITERS) {
        if(std::chrono::steady_clock::now() > deadline) {
          fail("lost notify between prepare_wait and commit_wait");
        }
        std::this_thread::yield();
      }

      if(!predicate.load(std::memory_order_seq_cst)) {
        fail("predicate was not set by notifier side");
      }

      if(notifier.num_waiters() != 0) {
        fail("waiter remained registered after pre-wait notification");
      }
    }
  }

  stop.store(true, std::memory_order_relaxed);
  start_iter.store(TOTAL_ITERS + 1, std::memory_order_release);
  release_iter.store(TOTAL_ITERS + 1, std::memory_order_relaxed);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

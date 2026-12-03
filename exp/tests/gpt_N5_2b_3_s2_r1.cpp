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
  using clock = std::chrono::steady_clock;

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  // Use enough waiters to make it likely that notify_all observes some waiters
  // already on the committed stack while others are still in the tiny window
  // between being linked into the stack and actually parking.
  int N = static_cast<int>(hc) * 16;
  if(N < 128) {
    N = 128;
  }
  if(N > 512) {
    N = 512;
  }

  constexpr int MAX_ROUNDS = 5000;
  const auto global_deadline = clock::now() + std::chrono::seconds(24);
  const auto stop_starting_rounds = clock::now() + std::chrono::seconds(22);

  tf::NonblockingNotifier notifier(static_cast<size_t>(N));

  std::atomic<bool> predicate {false};
  std::atomic<int> current_round {-1};
  std::atomic<bool> release_commit {false};
  std::atomic<int> ready {0};
  std::atomic<int> done {0};

  std::vector<std::thread> waiters;
  waiters.reserve(static_cast<size_t>(N));

  for(int id = 0; id < N; ++id) {
    waiters.emplace_back([&, id] {
      int seen_round = -1;

      for(;;) {
        int r = current_round.load(std::memory_order_seq_cst);
        while(r == seen_round || r == -1) {
          if(r == -2) {
            return;
          }
          std::this_thread::yield();
          r = current_round.load(std::memory_order_seq_cst);
        }

        if(r == -2) {
          return;
        }

        seen_round = r;

        if(predicate.load(std::memory_order_seq_cst)) {
          fail("predicate unexpectedly true before prepare_wait");
        }

        notifier.prepare_wait(static_cast<size_t>(id));

        // Required second predicate check.  The main thread waits until all
        // waiters have completed this check before it releases them to commit.
        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(static_cast<size_t>(id));
          fail("predicate became true before controlled release");
        }

        ready.fetch_add(1, std::memory_order_seq_cst);

        while(!release_commit.load(std::memory_order_seq_cst)) {
          if(current_round.load(std::memory_order_seq_cst) == -2) {
            notifier.cancel_wait(static_cast<size_t>(id));
            return;
          }
          std::this_thread::yield();
        }

        // The notify_all in the main thread is intentionally timed to race
        // with this call.  A buggy implementation can lose the wakeup after
        // linking this waiter into the stack but before the waiter actually
        // parks.
        notifier.commit_wait(static_cast<size_t>(id));

        if(!predicate.load(std::memory_order_seq_cst)) {
          fail("commit_wait returned before predicate was set");
        }

        done.fetch_add(1, std::memory_order_seq_cst);
      }
    });
  }

  auto wait_until_ready = [&](int round, clock::time_point deadline) {
    while(ready.load(std::memory_order_seq_cst) != N) {
      if(clock::now() > deadline) {
        std::fprintf(stderr, "round %d: ready=%d of %d\n",
                     round, ready.load(std::memory_order_seq_cst), N);
        fail("not all waiters reached the prepare_wait-to-commit_wait window");
      }
      std::this_thread::yield();
    }
  };

  auto wait_until_done = [&](int round, clock::time_point deadline) {
    while(done.load(std::memory_order_seq_cst) != N) {
      if(clock::now() > deadline) {
        std::fprintf(stderr,
                     "round %d: done=%d of %d, notifier.num_waiters()=%zu\n",
                     round,
                     done.load(std::memory_order_seq_cst),
                     N,
                     notifier.num_waiters());
        fail("a waiter was lost when notify raced with commit_wait");
      }
      std::this_thread::yield();
    }
  };

  auto wait_for_some_committed_waiters =
    [&](int round, size_t target, clock::time_point deadline) {
      while(notifier.num_waiters() < target) {
        if(clock::now() > deadline) {
          std::fprintf(stderr,
                       "round %d: only %zu committed waiters observed, target=%zu\n",
                       round,
                       notifier.num_waiters(),
                       target);
          fail("waiters did not commit to the notifier stack");
        }
        std::this_thread::yield();
      }
    };

  int round = 0;

  for(; round < MAX_ROUNDS && clock::now() < stop_starting_rounds; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);

    predicate.store(false, std::memory_order_seq_cst);
    release_commit.store(false, std::memory_order_seq_cst);
    ready.store(0, std::memory_order_seq_cst);
    done.store(0, std::memory_order_seq_cst);

    auto round_deadline = clock::now() + std::chrono::seconds(4);
    if(round_deadline > global_deadline) {
      round_deadline = global_deadline;
    }

    current_round.store(round, std::memory_order_seq_cst);

    wait_until_ready(round, round_deadline);

    // Release all waiters from the prewait phase at once.  They will now
    // contend in commit_wait.
    release_commit.store(true, std::memory_order_seq_cst);

    // Vary notification timing.  Some rounds notify very early, some after a
    // small delay, and some wait until at least a few waiters have fully parked.
    // This samples the narrow race window much better than a deterministic
    // prewait-only interleaving.
    switch(round % 6) {
      case 0: {
        // Immediate notification: often hits prewaiters only, but is useful
        // coverage for the boundary.
      } break;

      case 1: {
        int spins = 8 + ((round * 17) & 255);
        for(int i = 0; i < spins; ++i) {
          std::atomic_signal_fence(std::memory_order_seq_cst);
        }
      } break;

      case 2: {
        int yields = 1 + ((round / 6) & 7);
        for(int i = 0; i < yields; ++i) {
          std::this_thread::yield();
        }
      } break;

      case 3: {
        wait_for_some_committed_waiters(round, 1, round_deadline);
      } break;

      case 4: {
        wait_for_some_committed_waiters(round, static_cast<size_t>(N / 16 + 1), round_deadline);
      } break;

      case 5: {
        wait_for_some_committed_waiters(round, static_cast<size_t>(N / 4 + 1), round_deadline);
      } break;
    }

    predicate.store(true, std::memory_order_seq_cst);
    notifier.notify_all();

    wait_until_done(round, round_deadline);

    if(clock::now() > global_deadline) {
      fail("test exceeded its self-imposed time budget");
    }
  }

  current_round.store(-2, std::memory_order_seq_cst);

  for(auto& t : waiters) {
    t.join();
  }

  return 0;
}

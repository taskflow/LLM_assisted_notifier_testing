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
  int threads = hc ? static_cast<int>(hc * 2) : 16;
  if(threads < 8) {
    threads = 8;
  }
  if(threads > 32) {
    threads = 32;
  }

  constexpr int MAX_ROUNDS = 20000;

  tf::NonblockingNotifier notifier(static_cast<size_t>(threads));

  std::atomic<int> current_round {0};
  std::atomic<int> release_round {0};
  std::atomic<int> predicate_round {0};

  std::atomic<int> entered {0};   // passed the first false predicate check
  std::atomic<int> prepared {0};  // completed prepare_wait
  std::atomic<int> done {0};

  auto wait_for_count = [](std::atomic<int>& counter, int target, std::chrono::milliseconds limit) {
    auto deadline = clock::now() + limit;
    int spins = 0;
    while(counter.load(std::memory_order_acquire) < target) {
      if(clock::now() >= deadline) {
        return false;
      }
      if((++spins & 63) == 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
      else {
        std::this_thread::yield();
      }
    }
    return true;
  };

  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(threads));

  for(int tid = 0; tid < threads; ++tid) {
    workers.emplace_back([&, tid] {
      int last_round = 0;

      for(;;) {
        int r = current_round.load(std::memory_order_acquire);
        while(r == last_round) {
          std::this_thread::yield();
          r = current_round.load(std::memory_order_acquire);
        }

        if(r < 0) {
          return;
        }

        last_round = r;

        if(predicate_round.load(std::memory_order_seq_cst) >= r) {
          done.fetch_add(1, std::memory_order_release);
          continue;
        }

        entered.fetch_add(1, std::memory_order_acq_rel);

        // Deliberately widen the window between the first false predicate check
        // and prepare_wait.  Some rounds notify in this interval.
        unsigned delay = 16u + ((static_cast<unsigned>(tid) * 17u +
                                 static_cast<unsigned>(r) * 13u) & 127u);
        for(unsigned i = 0; i < delay; ++i) {
          if((i & 15u) == 0u) {
            std::this_thread::yield();
          }
          else {
            std::atomic_signal_fence(std::memory_order_seq_cst);
          }
        }

        notifier.prepare_wait(static_cast<size_t>(tid));
        prepared.fetch_add(1, std::memory_order_acq_rel);

        while(release_round.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }

        // Add a small deterministic skew after the gate so that notify_all can
        // race with a mixture of prewaiters, committing waiters, and parked waiters.
        unsigned skew = (static_cast<unsigned>(tid * 31 + r * 7) & 31u);
        for(unsigned i = 0; i < skew; ++i) {
          std::atomic_signal_fence(std::memory_order_seq_cst);
        }

        if(predicate_round.load(std::memory_order_seq_cst) >= r) {
          notifier.cancel_wait(static_cast<size_t>(tid));
        }
        else {
          notifier.commit_wait(static_cast<size_t>(tid));

          if(predicate_round.load(std::memory_order_seq_cst) < r) {
            fail("commit_wait returned before the predicate was set");
          }
        }

        done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto global_deadline = clock::now() + std::chrono::seconds(18);

  int completed_rounds = 0;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    entered.store(0, std::memory_order_release);
    prepared.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    predicate_round.store(r - 1, std::memory_order_seq_cst);
    current_round.store(r, std::memory_order_release);

    const int mode = r & 3;

    if(mode == 0) {
      // Lost-wakeup stress: every worker has observed predicate=false, but
      // notification may occur before some of them publish prepare_wait.
      if(!wait_for_count(entered, threads, std::chrono::milliseconds(3000))) {
        fail("workers did not reach the initial wait window in time");
      }

      predicate_round.store(r, std::memory_order_seq_cst);
      notifier.notify_all();
      release_round.store(r, std::memory_order_release);
    }
    else {
      if(!wait_for_count(prepared, threads, std::chrono::milliseconds(3000))) {
        fail("workers did not reach prepare_wait in time");
      }

      if(mode == 1) {
        // All workers are in prewait when notify_all runs.
        predicate_round.store(r, std::memory_order_seq_cst);
        notifier.notify_all();
        release_round.store(r, std::memory_order_release);
      }
      else if(mode == 2) {
        // Race notification against commit_wait.
        release_round.store(r, std::memory_order_release);
        std::this_thread::yield();
        predicate_round.store(r, std::memory_order_seq_cst);
        notifier.notify_all();
      }
      else {
        // Let correct implementations actually park.  No worker may finish
        // before the predicate is set.
        release_round.store(r, std::memory_order_release);

        auto early_until = clock::now() + std::chrono::microseconds(300);
        while(clock::now() < early_until) {
          if(done.load(std::memory_order_acquire) != 0) {
            fail("waiter completed before notification");
          }
          std::this_thread::yield();
        }

        predicate_round.store(r, std::memory_order_seq_cst);
        notifier.notify_all();
      }
    }

    if(!wait_for_count(done, threads, std::chrono::milliseconds(3000))) {
      fail("lost wakeup: not all waiters completed after notify_all");
    }

    completed_rounds = r;
  }

  current_round.store(-1, std::memory_order_release);

  for(auto& t : workers) {
    t.join();
  }

  std::fprintf(stderr, "completed %d rounds with %d worker threads\n", completed_rounds, threads);
  return 0;
}

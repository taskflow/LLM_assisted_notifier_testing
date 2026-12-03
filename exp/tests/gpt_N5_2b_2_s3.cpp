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
    hc = 8;
  }

  // Oversubscribe enough to create preemption and scheduling churn, but cap the
  // count to keep the test well inside the time limit on small machines.
  size_t W = static_cast<size_t>(hc) * 8;
  if(W < 64) {
    W = 64;
  }
  if(W > 256) {
    W = 256;
  }

  constexpr int MAX_ROUNDS = 200000;

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> round {0};
  std::atomic<int> predicate {0};
  std::atomic<size_t> prepared {0};
  std::atomic<size_t> done {0};
  std::atomic<bool> gate {false};
  std::atomic<bool> stop {false};

  std::vector<std::thread> workers;
  workers.reserve(W);

  for(size_t id = 0; id < W; ++id) {
    workers.emplace_back([&, id] {
      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        while(!stop.load(std::memory_order_acquire) &&
              round.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        notifier.prepare_wait(id);
        prepared.fetch_add(1, std::memory_order_acq_rel);

        while(!gate.load(std::memory_order_acquire)) {
          if(stop.load(std::memory_order_acquire)) {
            notifier.cancel_wait(id);
            done.fetch_add(1, std::memory_order_acq_rel);
            return;
          }
          std::this_thread::yield();
        }

        if(predicate.load(std::memory_order_seq_cst) == r) {
          notifier.cancel_wait(id);
        }
        else {
          notifier.commit_wait(id);
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto start = clock::now();
  const auto stop_starting_rounds = start + std::chrono::seconds(18);
  int completed_rounds = 0;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(clock::now() >= stop_starting_rounds) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_seq_cst);
    done.store(0, std::memory_order_seq_cst);
    gate.store(false, std::memory_order_seq_cst);

    // predicate == r means "true" for this round; before this store happens,
    // each worker's recheck sees the predicate as false for round r.
    round.store(r, std::memory_order_release);

    while(prepared.load(std::memory_order_acquire) < W) {
      std::this_thread::yield();
    }

    // Release all waiters into commit_wait at nearly the same time.
    gate.store(true, std::memory_order_release);

    // Try to notify while commits are still flowing.  The target varies so the
    // notification lands at different points in the commit wave.  We do not
    // wait too long, because notifying after everyone is already parked is less
    // likely to expose the lost-wakeup window.
    size_t target;
    switch(r & 7) {
      case 0: target = 1; break;
      case 1: target = 2; break;
      case 2: target = W / 16; break;
      case 3: target = W / 8; break;
      case 4: target = W / 4; break;
      case 5: target = W / 2; break;
      default:
        target = 1 + (static_cast<size_t>(r) * 13) % (W / 2 + 1);
        break;
    }
    if(target < 1) {
      target = 1;
    }
    if(target > W) {
      target = W;
    }

    const auto timing_deadline =
      clock::now() + std::chrono::microseconds(250 + (r % 5) * 50);

    while(clock::now() < timing_deadline) {
      if(notifier.num_waiters() >= target) {
        break;
      }
    }

    // Correct condition-variable/event-count protocol: publish the predicate
    // first, then notify.
    predicate.store(r, std::memory_order_seq_cst);
    notifier.notify_all();

    const auto done_deadline = clock::now() + std::chrono::seconds(3);

    while(done.load(std::memory_order_acquire) < W) {
      if(clock::now() > done_deadline) {
        std::fprintf(
          stderr,
          "round=%d done=%zu/%zu num_waiters=%zu\n",
          r,
          done.load(std::memory_order_acquire),
          W,
          notifier.num_waiters()
        );
        fail("not all waiters returned after predicate=true and notify_all");
      }
      std::this_thread::yield();
    }

    completed_rounds = r;
  }

  stop.store(true, std::memory_order_release);
  round.store(MAX_ROUNDS + 1, std::memory_order_release);

  for(auto& t : workers) {
    t.join();
  }

  std::fprintf(stderr, "completed %d rounds with %zu waiters\n", completed_rounds, W);
  return 0;
}

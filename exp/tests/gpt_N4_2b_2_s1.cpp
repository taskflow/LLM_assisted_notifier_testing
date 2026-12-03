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
  using namespace std::chrono;

  unsigned hc = std::thread::hardware_concurrency();
  size_t W = hc ? static_cast<size_t>(hc) * 2u : 16u;
  if(W < 8) {
    W = 8;
  }
  if(W > 32) {
    W = 32;
  }

  constexpr int ROUNDS = 500;

  tf::NonblockingNotifier notifier(W);

  std::atomic<bool> predicate {false};
  std::atomic<bool> stop {false};

  // current_round releases workers into a round.
  // gate_round releases workers from the forced pre-commit window.
  std::atomic<int> current_round {-1};
  std::atomic<int> gate_round {-1};

  std::atomic<int> ready {0};
  std::atomic<int> returned {0};

  std::vector<std::thread> threads;
  threads.reserve(W);

  for(size_t id = 0; id < W; ++id) {
    threads.emplace_back([&, id] {
      for(int r = 0; r < ROUNDS; ++r) {
        while(current_round.load(std::memory_order_seq_cst) < r) {
          if(stop.load(std::memory_order_seq_cst)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_seq_cst)) {
          return;
        }

        notifier.prepare_wait(id);

        // This is the required second predicate check.  The main thread keeps
        // predicate false until every worker has passed this point.
        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(id);
          returned.fetch_add(1, std::memory_order_seq_cst);
          continue;
        }

        ready.fetch_add(1, std::memory_order_seq_cst);

        // Forced "preemption" point: the waiter has rechecked the predicate
        // and is about to commit, but the notifier is allowed to run first.
        while(gate_round.load(std::memory_order_seq_cst) < r) {
          std::this_thread::yield();
        }

        notifier.commit_wait(id);
        returned.fetch_add(1, std::memory_order_seq_cst);
      }
    });
  }

  const auto test_deadline = steady_clock::now() + seconds(22);

  for(int r = 0; r < ROUNDS; ++r) {
    if(test_deadline - steady_clock::now() < seconds(14)) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    predicate.store(false, std::memory_order_seq_cst);
    ready.store(0, std::memory_order_seq_cst);
    returned.store(0, std::memory_order_seq_cst);

    current_round.store(r, std::memory_order_seq_cst);

    const auto ready_deadline = steady_clock::now() + seconds(10);
    while(ready.load(std::memory_order_seq_cst) < static_cast<int>(W)) {
      if(steady_clock::now() >= ready_deadline) {
        fail("not all waiters reached the forced pre-commit window");
      }
      std::this_thread::yield();
    }

    // Give all workers a chance to settle into the gate spin after the second
    // predicate check.  This widens the precise notify-before-commit window.
    std::this_thread::sleep_for(microseconds(50));

    predicate.store(true, std::memory_order_seq_cst);
    notifier.notify_all();

    // Keep the waiters held briefly after the notification so commit_wait sees
    // the already-notified prewaiter state when released.
    std::this_thread::sleep_for(microseconds(50));

    gate_round.store(r, std::memory_order_seq_cst);

    const auto return_deadline = steady_clock::now() + seconds(3);
    while(returned.load(std::memory_order_seq_cst) < static_cast<int>(W)) {
      if(steady_clock::now() >= return_deadline) {
        fail("waiter did not return after notify_all covered its prewait state");
      }
      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier still reports committed waiters after all waiters returned");
    }
  }

  stop.store(true, std::memory_order_seq_cst);
  current_round.store(ROUNDS, std::memory_order_seq_cst);
  gate_round.store(ROUNDS, std::memory_order_seq_cst);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

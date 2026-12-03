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

template <typename Pred>
void wait_or_fail(Pred&& pred, std::chrono::milliseconds timeout, const char* why) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

}  // namespace

int main() {
  using namespace std::chrono;

  constexpr int NUM_WAITERS = 32;
  constexpr int MAX_ROUNDS = 5000;

  const auto test_start = steady_clock::now();
  const auto max_runtime = seconds(20);
  const auto timeout = milliseconds(2500);
  const auto settle_time = milliseconds(2);

  tf::AtomicNotifier notifier(NUM_WAITERS);

  std::atomic<bool> stop {false};
  std::atomic<int> current_round {0};
  std::atomic<int> commit_round {0};

  std::atomic<int> prepared {0};
  std::atomic<int> committing {0};
  std::atomic<int> woken {0};
  std::atomic<int> done {0};

  std::vector<std::thread> threads;
  threads.reserve(NUM_WAITERS);

  for(int i = 0; i < NUM_WAITERS; ++i) {
    threads.emplace_back([&, i] {
      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        while(current_round.load(std::memory_order_seq_cst) < r) {
          if(stop.load(std::memory_order_seq_cst)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_seq_cst)) {
          return;
        }

        notifier.prepare_wait(static_cast<size_t>(i));
        prepared.fetch_add(1, std::memory_order_seq_cst);

        while(commit_round.load(std::memory_order_seq_cst) < r) {
          if(stop.load(std::memory_order_seq_cst)) {
            return;
          }
          std::this_thread::yield();
        }

        // This counter is deliberately incremented immediately before commit_wait.
        // The main thread waits for all threads to reach this point, then lets them
        // settle so they are actually blocked in the committed waiter state before
        // calling notify_all.
        committing.fetch_add(1, std::memory_order_seq_cst);

        notifier.commit_wait(static_cast<size_t>(i));

        woken.fetch_add(1, std::memory_order_seq_cst);
        done.fetch_add(1, std::memory_order_seq_cst);
      }
    });
  }

  int completed_rounds = 0;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(steady_clock::now() - test_start >= max_runtime) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_seq_cst);
    committing.store(0, std::memory_order_seq_cst);
    woken.store(0, std::memory_order_seq_cst);
    done.store(0, std::memory_order_seq_cst);

    current_round.store(r, std::memory_order_seq_cst);

    wait_or_fail([&] {
      return prepared.load(std::memory_order_seq_cst) == NUM_WAITERS;
    }, timeout, "timeout waiting for all waiters to prepare");

    if(notifier.num_waiters() != static_cast<size_t>(NUM_WAITERS)) {
      fail("wrong waiter count after prepare_wait");
    }

    commit_round.store(r, std::memory_order_seq_cst);

    wait_or_fail([&] {
      return committing.load(std::memory_order_seq_cst) == NUM_WAITERS;
    }, timeout, "timeout waiting for all waiters to enter commit_wait");

    const auto settle_deadline = steady_clock::now() + settle_time;
    while(steady_clock::now() < settle_deadline) {
      if(woken.load(std::memory_order_seq_cst) != 0) {
        fail("waiter woke before notification");
      }
      std::this_thread::yield();
    }

    if(woken.load(std::memory_order_seq_cst) != 0) {
      fail("waiter woke before notification");
    }

    if(notifier.num_waiters() != static_cast<size_t>(NUM_WAITERS)) {
      fail("wrong waiter count before notify_all");
    }

    notifier.notify_all();

    wait_or_fail([&] {
      int n = woken.load(std::memory_order_seq_cst);
      if(n > NUM_WAITERS) {
        fail("too many waiters woke");
      }
      return n == NUM_WAITERS;
    }, timeout, "timeout waiting for all committed waiters to wake");

    wait_or_fail([&] {
      return done.load(std::memory_order_seq_cst) == NUM_WAITERS;
    }, timeout, "timeout waiting for woken waiters to finish round");

    if(woken.load(std::memory_order_seq_cst) != NUM_WAITERS) {
      fail("wrong number of waiters woke");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter count did not return to zero");
    }

    completed_rounds = r;
  }

  stop.store(true, std::memory_order_seq_cst);
  current_round.store(MAX_ROUNDS + 1, std::memory_order_seq_cst);
  commit_round.store(MAX_ROUNDS + 1, std::memory_order_seq_cst);

  for(auto& t : threads) {
    if(t.joinable()) {
      t.join();
    }
  }

  if(completed_rounds == 0) {
    fail("no rounds completed");
  }

  return 0;
}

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

static bool wait_until_at_least_relaxed(
  std::atomic<int>& value,
  int target,
  std::chrono::steady_clock::time_point deadline
) {
  while(value.load(std::memory_order_relaxed) < target) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    value.wait(value.load(std::memory_order_relaxed), std::memory_order_relaxed);
    std::this_thread::yield();
  }
  return true;
}

int main() {
  const auto test_start = std::chrono::steady_clock::now();
  const auto soft_stop  = test_start + std::chrono::seconds(23);

  unsigned hc = std::thread::hardware_concurrency();
  int PAIRS = hc == 0 ? 8 : static_cast<int>(hc);
  if(PAIRS < 4) {
    PAIRS = 4;
  }
  if(PAIRS > 16) {
    PAIRS = 16;
  }

  constexpr int MAX_ROUNDS = 100000;

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() >= soft_stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    std::vector<tf::NonblockingNotifier*> notifiers;
    notifiers.reserve(PAIRS);

    for(int i = 0; i < PAIRS; ++i) {
      notifiers.push_back(new tf::NonblockingNotifier(1));
    }

    std::vector<std::atomic<bool>> predicates(PAIRS);
    std::vector<std::atomic<int>> stages(PAIRS);

    for(int i = 0; i < PAIRS; ++i) {
      predicates[i].store(false, std::memory_order_relaxed);
      stages[i].store(0, std::memory_order_relaxed);
    }

    std::atomic<int> ready {0};
    std::atomic<int> done  {0};

    std::vector<std::thread> waiters;
    waiters.reserve(PAIRS);

    for(int i = 0; i < PAIRS; ++i) {
      waiters.emplace_back([&, i] {
        if(predicates[i].load(std::memory_order_relaxed)) {
          fail("predicate true before waiter starts");
        }

        notifiers[i]->prepare_wait(0);

        // Required protocol recheck.  The main thread is not supposed to set
        // this predicate until after this waiter reports it is in the window.
        if(predicates[i].load(std::memory_order_relaxed)) {
          notifiers[i]->cancel_wait(0);
          fail("predicate changed before controlled notify");
        }

        // Deliberately relaxed: using release/acquire here would create a
        // happens-before edge from prepare_wait to notify_one and would hide
        // the missing seq_cst barrier in a broken notifier.
        stages[i].store(1, std::memory_order_relaxed);
        ready.fetch_add(1, std::memory_order_relaxed);
        ready.notify_one();

        int observed = stages[i].load(std::memory_order_relaxed);
        while(observed < 2) {
          stages[i].wait(observed, std::memory_order_relaxed);
          observed = stages[i].load(std::memory_order_relaxed);
        }

        // notify_one has already run while this waiter was in the pre-waiting
        // stage.  A correct implementation must consume that notification by
        // advancing the epoch, so commit_wait must return without parking.
        notifiers[i]->commit_wait(0);

        stages[i].store(3, std::memory_order_relaxed);
        done.fetch_add(1, std::memory_order_relaxed);
        done.notify_one();
        stages[i].notify_one();
      });
    }

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    if(!wait_until_at_least_relaxed(ready, PAIRS, deadline)) {
      // Avoid reporting a notifier bug if the machine simply did not schedule
      // all worker threads promptly.  Clean up conservatively and stop.
      for(int i = 0; i < PAIRS; ++i) {
        predicates[i].store(true, std::memory_order_relaxed);
        notifiers[i]->notify_all();
        stages[i].store(2, std::memory_order_relaxed);
        stages[i].notify_one();
      }
      for(auto& t : waiters) {
        t.join();
      }
      for(auto* n : notifiers) {
        delete n;
      }
      return 0;
    }

    // Each waiter has executed prepare_wait and then rechecked the predicate
    // as false.  The side-channel used to learn this is intentionally relaxed,
    // so it does not make the notifier's internal prewait increment visible.
    for(int i = 0; i < PAIRS; ++i) {
      predicates[i].store(true, std::memory_order_relaxed);
    }

    for(int i = 0; i < PAIRS; ++i) {
      notifiers[i]->notify_one();
    }

    for(int i = 0; i < PAIRS; ++i) {
      stages[i].store(2, std::memory_order_relaxed);
      stages[i].notify_one();
    }

    deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    if(!wait_until_at_least_relaxed(done, PAIRS, deadline)) {
      fail("commit_wait blocked after notify_one during prewait window");
    }

    for(auto& t : waiters) {
      t.join();
    }

    for(auto* n : notifiers) {
      delete n;
    }
  }

  return 0;
}

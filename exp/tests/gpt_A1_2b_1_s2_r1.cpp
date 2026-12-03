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

using SteadyClock = std::chrono::steady_clock;

static constexpr int PAIRS = 32;
static constexpr int MAX_ROUNDS = 100000;

template <typename Pred>
void wait_until_or_fail(Pred&& pred, SteadyClock::time_point deadline, const char* why) {
  while(!pred()) {
    if(SteadyClock::now() >= deadline) {
      fail(why);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

static inline void tiny_pause(unsigned n) {
  for(unsigned i=0; i<n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

int main() {
  std::vector<tf::AtomicNotifier*> notifiers;
  notifiers.reserve(PAIRS);
  for(int i=0; i<PAIRS; ++i) {
    notifiers.push_back(new tf::AtomicNotifier(1));
  }

  std::vector<std::atomic<int>> predicate(PAIRS);
  for(int i=0; i<PAIRS; ++i) {
    predicate[i].store(0, std::memory_order_relaxed);
  }

  std::atomic<int> go {0};
  std::atomic<int> fire {0};
  std::atomic<bool> stop {false};

  std::atomic<int> waiter_ready {0};
  std::atomic<int> notifier_ready {0};
  std::atomic<int> waiter_done {0};
  std::atomic<int> notifier_done {0};

  auto wait_for_round = [&](std::atomic<int>& phase, int r) -> bool {
    int cur = phase.load(std::memory_order_acquire);
    while(cur < r) {
      if(stop.load(std::memory_order_acquire)) {
        return false;
      }
      phase.wait(cur, std::memory_order_relaxed);
      cur = phase.load(std::memory_order_acquire);
    }
    return cur == r && !stop.load(std::memory_order_acquire);
  };

  std::vector<std::thread> threads;
  threads.reserve(2 * PAIRS);

  for(int i=0; i<PAIRS; ++i) {
    threads.emplace_back([&, i] {
      for(int r=1; r<=MAX_ROUNDS; ++r) {
        if(!wait_for_round(go, r)) {
          return;
        }

        // This is the first predicate check in the usual protocol.  The main
        // thread does not release notifiers until every waiter has observed the
        // predicate as false, so the subsequent notification races with the
        // waiter's prepare_wait/recheck path.
        if(predicate[i].load(std::memory_order_relaxed) != 0) {
          fail("predicate was not reset before waiter fast-path check");
        }

        waiter_ready.fetch_add(1, std::memory_order_release);

        if(!wait_for_round(fire, r)) {
          return;
        }

        // Vary the size of the vulnerable window between the initial predicate
        // check and prepare_wait.  A correct notifier must tolerate a waiter
        // being preempted here.
        unsigned mode = static_cast<unsigned>((r * 1315423911u) ^ (i * 2654435761u));
        if((mode & 7u) == 0u) {
          std::this_thread::yield();
        }
        else {
          tiny_pause(mode & 31u);
        }

        notifiers[i]->prepare_wait(0);

        // This second predicate check is the one protected by AtomicNotifier's
        // Dekker-style fence.  If prepare_wait lacks the required ordering, this
        // load can miss the notifier's store while the notifier misses the
        // registered waiter, causing commit_wait to sleep forever.
        if(predicate[i].load(std::memory_order_relaxed) == 0) {
          notifiers[i]->commit_wait(0);
        }
        else {
          notifiers[i]->cancel_wait(0);
        }

        waiter_done.fetch_add(1, std::memory_order_release);
      }
    });

    threads.emplace_back([&, i] {
      for(int r=1; r<=MAX_ROUNDS; ++r) {
        if(!wait_for_round(go, r)) {
          return;
        }

        notifier_ready.fetch_add(1, std::memory_order_release);

        if(!wait_for_round(fire, r)) {
          return;
        }

        unsigned mode = static_cast<unsigned>((r * 1103515245u) ^ (i * 12345u));
        if((mode & 7u) == 1u) {
          std::this_thread::yield();
        }
        else {
          tiny_pause((mode >> 3u) & 31u);
        }

        predicate[i].store(1, std::memory_order_relaxed);
        notifiers[i]->notify_one();

        notifier_done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto hard_deadline = SteadyClock::now() + std::chrono::seconds(24);

  int last_round = 0;

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    if(SteadyClock::now() + std::chrono::seconds(3) >= hard_deadline) {
      break;
    }

    last_round = r;

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    waiter_ready.store(0, std::memory_order_relaxed);
    notifier_ready.store(0, std::memory_order_relaxed);
    waiter_done.store(0, std::memory_order_relaxed);
    notifier_done.store(0, std::memory_order_relaxed);

    for(int i=0; i<PAIRS; ++i) {
      if(notifiers[i]->num_waiters() != 0) {
        fail("round started with registered waiters");
      }
      predicate[i].store(0, std::memory_order_relaxed);
    }

    go.store(r, std::memory_order_release);
    go.notify_all();

    wait_until_or_fail([&] {
      return waiter_ready.load(std::memory_order_acquire) == PAIRS;
    }, SteadyClock::now() + std::chrono::seconds(2),
       "timeout waiting for waiters to reach the pre-prepare race point");

    wait_until_or_fail([&] {
      return notifier_ready.load(std::memory_order_acquire) == PAIRS;
    }, SteadyClock::now() + std::chrono::seconds(2),
       "timeout waiting for notifiers to reach the race point");

    fire.store(r, std::memory_order_release);
    fire.notify_all();

    wait_until_or_fail([&] {
      return notifier_done.load(std::memory_order_acquire) == PAIRS;
    }, SteadyClock::now() + std::chrono::seconds(2),
       "timeout waiting for notifiers to finish");

    wait_until_or_fail([&] {
      return waiter_done.load(std::memory_order_acquire) == PAIRS;
    }, SteadyClock::now() + std::chrono::seconds(2),
       "lost wakeup: waiter slept after racing notification");

    for(int i=0; i<PAIRS; ++i) {
      if(predicate[i].load(std::memory_order_relaxed) != 1) {
        fail("predicate was not set by notifier");
      }
      if(notifiers[i]->num_waiters() != 0) {
        fail("waiter remained registered after round completed");
      }
    }
  }

  stop.store(true, std::memory_order_release);
  go.store(MAX_ROUNDS + 1, std::memory_order_release);
  fire.store(MAX_ROUNDS + 1, std::memory_order_release);
  go.notify_all();
  fire.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  for(int i=0; i<PAIRS; ++i) {
    if(notifiers[i]->num_waiters() != 0) {
      fail("test ended with registered waiters");
    }
    delete notifiers[i];
  }

  (void)last_round;
  return 0;
}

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

using Clock = std::chrono::steady_clock;

static void spin_until_or_fail(bool (*dummy)() = nullptr) {
  (void)dummy;
}

template <typename Pred>
void wait_or_fail(Pred&& pred, Clock::time_point deadline, const char* why) {
  while (!pred()) {
    if (Clock::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  size_t W = hc ? static_cast<size_t>(hc) * 2 : 16;
  if (W < 8) {
    W = 8;
  }
  if (W > 64) {
    W = 64;
  }

  constexpr int MAX_ROUNDS = 1000000;
  const auto global_deadline = Clock::now() + std::chrono::seconds(22);

  std::vector<tf::NonblockingNotifier*> notifiers;
  notifiers.reserve(W);
  for (size_t i = 0; i < W; ++i) {
    notifiers.push_back(new tf::NonblockingNotifier(1));
  }

  std::vector<std::atomic<int>> predicate(W);
  std::vector<std::atomic<int>> ready(W);
  for (size_t i = 0; i < W; ++i) {
    predicate[i].store(0, std::memory_order_relaxed);
    ready[i].store(0, std::memory_order_relaxed);
  }

  std::atomic<int> round_no{0};
  std::atomic<int> fire{0};
  std::atomic<int> completed{0};

  std::vector<std::thread> waiters;
  std::vector<std::thread> signalers;
  waiters.reserve(W);
  signalers.reserve(W);

  for (size_t wid = 0; wid < W; ++wid) {
    waiters.emplace_back([&, wid] {
      int seen = 0;

      for (;;) {
        int r = round_no.load(std::memory_order_acquire);
        while (r == seen) {
          round_no.wait(r, std::memory_order_acquire);
          r = round_no.load(std::memory_order_acquire);
        }

        if (r < 0) {
          return;
        }

        seen = r;

        if (predicate[wid].load(std::memory_order_relaxed) != 0) {
          fail("predicate was true before the round started");
        }

        // Publish that this waiter has observed the predicate as false.
        // The main thread will release both this waiter and its signaler after
        // all waiters are in this vulnerable window.
        ready[wid].store(r, std::memory_order_release);

        while (fire.load(std::memory_order_acquire) != r) {
          std::this_thread::yield();
        }

        // Proper two-phase wait protocol.  The notification races with this
        // prepare/recheck/commit sequence.  A correct implementation must not
        // lose the wakeup: either the recheck observes predicate==true, or the
        // notifier observes this prewaiter/committed waiter.
        if (predicate[wid].load(std::memory_order_relaxed) == 0) {
          notifiers[wid]->prepare_wait(0);

          if (predicate[wid].load(std::memory_order_relaxed) == 0) {
            notifiers[wid]->commit_wait(0);
          }
          else {
            notifiers[wid]->cancel_wait(0);
          }
        }

        completed.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  for (size_t wid = 0; wid < W; ++wid) {
    signalers.emplace_back([&, wid] {
      int seen = 0;

      for (;;) {
        int r = round_no.load(std::memory_order_acquire);
        while (r == seen) {
          round_no.wait(r, std::memory_order_acquire);
          r = round_no.load(std::memory_order_acquire);
        }

        if (r < 0) {
          return;
        }

        seen = r;

        while (ready[wid].load(std::memory_order_acquire) != r) {
          std::this_thread::yield();
        }

        while (fire.load(std::memory_order_acquire) != r) {
          std::this_thread::yield();
        }

        // Store the predicate immediately before notifying.  This is the side
        // of the two-phase protocol that must race safely against prepare_wait.
        predicate[wid].store(1, std::memory_order_relaxed);

        switch (r % 3) {
          case 0:
            notifiers[wid]->notify_one();
            break;
          case 1:
            notifiers[wid]->notify_n(1);
            break;
          default:
            notifiers[wid]->notify_all();
            break;
        }
      }
    });
  }

  int last_round = 0;

  for (int round = 1; round <= MAX_ROUNDS; ++round) {
    if (Clock::now() >= global_deadline) {
      break;
    }

    last_round = round;

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    completed.store(0, std::memory_order_release);
    fire.store(0, std::memory_order_release);

    for (size_t i = 0; i < W; ++i) {
      predicate[i].store(0, std::memory_order_relaxed);
      ready[i].store(0, std::memory_order_relaxed);
    }

    round_no.store(round, std::memory_order_release);
    round_no.notify_all();

    const auto ready_deadline = Clock::now() + std::chrono::seconds(3);
    wait_or_fail([&] {
      for (size_t i = 0; i < W; ++i) {
        if (ready[i].load(std::memory_order_acquire) != round) {
          return false;
        }
      }
      return true;
    }, ready_deadline, "timeout waiting for waiters to enter the pre-prepare race window");

    // Release waiters and signalers together.  The notify side sets the
    // predicate and calls notify_* while the waiter side executes
    // prepare_wait/recheck/commit_wait.
    fire.store(round, std::memory_order_release);

    const auto done_deadline = Clock::now() + std::chrono::seconds(3);
    wait_or_fail([&] {
      return completed.load(std::memory_order_acquire) == static_cast<int>(W);
    }, done_deadline, "timeout waiting for all raced waiters to complete; probable lost wakeup");

    for (size_t i = 0; i < W; ++i) {
      if (notifiers[i]->num_waiters() != 0) {
        fail("waiter remained committed after the round completed");
      }
    }
  }

  round_no.store(-1, std::memory_order_release);
  round_no.notify_all();

  for (auto& t : waiters) {
    t.join();
  }
  for (auto& t : signalers) {
    t.join();
  }

  for (auto* n : notifiers) {
    delete n;
  }

  (void)last_round;
  return 0;
}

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

using clock_type = std::chrono::steady_clock;

struct alignas(64) Slot {
  tf::AtomicNotifier notifier;
  std::atomic<int> predicate {0};
  std::atomic<int> waiter_ready {0};
  std::atomic<int> waiter_done {0};

  Slot() : notifier(1) {}
};

void spin_until(const std::atomic<int>& x, int value) {
  while(x.load(std::memory_order_acquire) != value) {
    std::this_thread::yield();
  }
}

}  // namespace

int main() {
  const unsigned hw = std::thread::hardware_concurrency();

  // Oversubscribe enough to increase preemption/interleaving, but keep the
  // thread count moderate so the test remains bounded on small machines.
  const int pairs = hw == 0 ? 32 : (hw < 4 ? 32 : (hw > 32 ? 128 : int(hw) * 4));

  // Enough rounds to sample the narrow race window repeatedly, while the global
  // time limit below prevents pathological slow machines from exceeding budget.
  const int max_rounds = 2000;

  const auto test_start = clock_type::now();
  const auto global_limit = std::chrono::seconds(23);

  for(int round = 0; round < max_rounds; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    if(clock_type::now() - test_start > global_limit) {
      return 0;
    }

    std::vector<Slot*> slots;
    slots.reserve(pairs);
    for(int i = 0; i < pairs; ++i) {
      slots.push_back(new Slot());
    }

    std::atomic<int> start_waiters {0};
    std::atomic<int> start_notifiers {0};

    std::vector<std::thread> waiters;
    std::vector<std::thread> notifiers;
    waiters.reserve(pairs);
    notifiers.reserve(pairs);

    for(int i = 0; i < pairs; ++i) {
      Slot* s = slots[i];

      waiters.emplace_back([s, &start_waiters]() {
        spin_until(start_waiters, 1);

        if(s->predicate.load(std::memory_order_acquire) != 0) {
          s->waiter_done.store(1, std::memory_order_release);
          return;
        }

        s->notifier.prepare_wait(0);
        s->waiter_ready.store(1, std::memory_order_release);

        // Widen the race window between prepare_wait and the second predicate
        // check.  A correct implementation must tolerate notification at any
        // point in this interval.
        for(int k = 0; k < 64; ++k) {
          std::this_thread::yield();
        }

        if(s->predicate.load(std::memory_order_acquire) != 0) {
          s->notifier.cancel_wait(0);
          s->waiter_done.store(1, std::memory_order_release);
          return;
        }

        s->notifier.commit_wait(0);

        if(s->predicate.load(std::memory_order_acquire) == 0) {
          fail("waiter woke before predicate became true");
        }

        s->waiter_done.store(1, std::memory_order_release);
      });

      notifiers.emplace_back([s, &start_notifiers]() {
        spin_until(start_notifiers, 1);

        // Let the waiter get very close to the vulnerable region, but do not
        // require it to have reached commit_wait.  The intended protocol says
        // notify racing with prepare/commit must still be observed.
        while(s->waiter_ready.load(std::memory_order_acquire) == 0) {
          std::this_thread::yield();
        }

        s->predicate.store(1, std::memory_order_release);
        s->notifier.notify_one();
      });
    }

    start_waiters.store(1, std::memory_order_release);

    // Give all waiters a chance to execute prepare_wait, then release all
    // notifiers as a burst to maximize concurrent notify/commit races.
    const auto ready_deadline = clock_type::now() + std::chrono::milliseconds(250);
    for(;;) {
      int ready = 0;
      for(int i = 0; i < pairs; ++i) {
        ready += slots[i]->waiter_ready.load(std::memory_order_acquire);
      }
      if(ready == pairs) {
        break;
      }
      if(clock_type::now() > ready_deadline) {
        break;
      }
      std::this_thread::yield();
    }

    start_notifiers.store(1, std::memory_order_release);

    // Correct behavior should complete very quickly after every notifier has set
    // its predicate.  Use a bounded deadline to detect a stuck waiter without
    // hanging the harness.
    const auto deadline = clock_type::now() + std::chrono::milliseconds(750);
    bool all_done = false;

    while(clock_type::now() < deadline) {
      int done = 0;
      for(int i = 0; i < pairs; ++i) {
        done += slots[i]->waiter_done.load(std::memory_order_acquire);
      }
      if(done == pairs) {
        all_done = true;
        break;
      }
      std::this_thread::yield();
    }

    if(!all_done) {
      int predicates_true = 0;
      int done = 0;
      int ready = 0;
      for(int i = 0; i < pairs; ++i) {
        predicates_true += slots[i]->predicate.load(std::memory_order_acquire) != 0;
        done += slots[i]->waiter_done.load(std::memory_order_acquire) != 0;
        ready += slots[i]->waiter_ready.load(std::memory_order_acquire) != 0;
      }

      std::fprintf(
        stderr,
        "round %d: ready=%d/%d predicates_true=%d/%d done=%d/%d\n",
        round, ready, pairs, predicates_true, pairs, done, pairs
      );

      if(predicates_true == pairs && done < pairs) {
        fail("lost wakeup: predicate is true and notify_one returned, but waiter did not finish");
      }

      fail("test did not make progress within bounded deadline");
    }

    for(auto& t : notifiers) {
      t.join();
    }
    for(auto& t : waiters) {
      t.join();
    }

    for(Slot* s : slots) {
      delete s;
    }
  }

  return 0;
}

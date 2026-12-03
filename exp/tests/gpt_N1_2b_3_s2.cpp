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
  using namespace std::chrono_literals;

  constexpr int MAX_ROUNDS = 2000;
  const auto global_stop = clock::now() + 16s;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(clock::now() >= global_stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};
    std::atomic<int> phase {0};
    // phase:
    //   0: waiter not yet in the controlled window
    //   1: waiter has called prepare_wait, rechecked predicate as false,
    //      and is intentionally paused before commit_wait
    //   2: notify_one has completed while the waiter was in that window
    std::atomic<bool> waiter_done {false};
    std::atomic<bool> notify_done {false};

    std::thread waiter([&] {
      if(!predicate.load(std::memory_order_acquire)) {
        notifier.prepare_wait(0);

        if(predicate.load(std::memory_order_acquire)) {
          notifier.cancel_wait(0);
          waiter_done.store(true, std::memory_order_release);
          return;
        }

        phase.store(1, std::memory_order_release);

        const auto local_deadline = clock::now() + 5s;
        while(phase.load(std::memory_order_acquire) == 1) {
          if(clock::now() > local_deadline) {
            fail("notifier did not complete while waiter was between prepare_wait and commit_wait");
          }
          std::this_thread::yield();
        }

        notifier.commit_wait(0);
      }

      if(!predicate.load(std::memory_order_acquire)) {
        fail("waiter returned even though predicate is still false");
      }

      waiter_done.store(true, std::memory_order_release);
    });

    const auto phase_deadline = clock::now() + 4s;
    while(phase.load(std::memory_order_acquire) != 1) {
      if(waiter_done.load(std::memory_order_acquire)) {
        fail("waiter left before the controlled prepare/commit window");
      }
      if(clock::now() > phase_deadline) {
        fail("waiter did not reach the prepare_wait-to-commit_wait window");
      }
      std::this_thread::yield();
    }

    std::thread notifier_thread([&] {
      predicate.store(true, std::memory_order_release);
      notifier.notify_one();
      phase.store(2, std::memory_order_release);
      notify_done.store(true, std::memory_order_release);
    });

    const auto done_deadline = clock::now() + 4s;
    while(!waiter_done.load(std::memory_order_acquire)) {
      if(clock::now() > done_deadline) {
        if(notify_done.load(std::memory_order_acquire)) {
          fail("lost wakeup: notify_one during prepare/commit window did not make commit_wait return");
        }
        else {
          fail("notify_one did not return while a pre-waiter was present");
        }
      }
      std::this_thread::yield();
    }

    if(!notify_done.load(std::memory_order_acquire)) {
      fail("waiter finished before notify_one completed the controlled interleaving");
    }

    notifier_thread.join();
    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("notifier reports a committed waiter after the pre-wait notification round");
    }
  }

  return 0;
}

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

using clock_type = std::chrono::steady_clock;

static void wait_until_or_fail(
  const std::atomic<size_t>& v,
  size_t expected,
  clock_type::time_point deadline,
  const char* why
) {
  while(v.load(std::memory_order_acquire) != expected) {
    if(clock_type::now() >= deadline) {
      fail(why);
    }
    std::this_thread::yield();
  }
}

int main() {
  constexpr size_t ROUNDS = 3000;

  unsigned hc = std::thread::hardware_concurrency();
  size_t N = hc ? static_cast<size_t>(hc) * 2 : 8;
  if(N < 4) {
    N = 4;
  }
  if(N > 16) {
    N = 16;
  }

  tf::AtomicNotifier notifier(N);

  // This is the user predicate protected by the notifier protocol.
  //
  // The intended protocol is:
  //
  //   waiter:   if(!predicate) {
  //               prepare_wait();
  //               if(!predicate) commit_wait();
  //               else cancel_wait();
  //             }
  //
  //   notifier: predicate = true;
  //             notify_all();
  //
  // The interesting bug is a lost wakeup when the notifier's state observation
  // races with the waiter's prepare/predicate recheck sequence.
  std::atomic<int> predicate {0};

  // Round coordination.
  std::atomic<int> phase {-1};
  std::atomic<int> go {0};

  // Per-round progress counters.
  std::atomic<size_t> poised {0};
  std::atomic<size_t> done {0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t i=0; i<N; ++i) {
    threads.emplace_back([&, i] {
      for(size_t r=0; r<ROUNDS; ++r) {
        while(phase.load(std::memory_order_acquire) != static_cast<int>(r)) {
          std::this_thread::yield();
        }

        // The phase acquire observes the main thread's reset of predicate to 0.
        // If this is already true, the round coordination is broken.
        if(predicate.load(std::memory_order_relaxed) != 0) {
          fail("predicate was true before the round race started");
        }

        // Announce that this waiter has performed the first failed predicate
        // check and is about to race prepare_wait against the notifier.
        poised.fetch_add(1, std::memory_order_release);

        while(go.load(std::memory_order_acquire) != static_cast<int>(r + 1)) {
          std::this_thread::yield();
        }

        // Race window: the main thread stores predicate=true and calls
        // notify_all immediately after releasing 'go'. A correct notifier must
        // ensure that either this waiter observes predicate=true here and
        // cancels, or the notifier observes this prepared waiter and wakes it.
        notifier.prepare_wait(i);

        if(predicate.load(std::memory_order_relaxed) == 0) {
          notifier.commit_wait(i);
        }
        else {
          notifier.cancel_wait(i);
        }

        done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto global_deadline = clock_type::now() + std::chrono::seconds(24);

  for(size_t r=0; r<ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %zu\n", r);
    std::fflush(stderr);

    if(clock_type::now() >= global_deadline) {
      fail("test exceeded its own time budget");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter count was nonzero at start of round");
    }

    predicate.store(0, std::memory_order_relaxed);
    poised.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    phase.store(static_cast<int>(r), std::memory_order_release);

    auto setup_deadline = clock_type::now() + std::chrono::seconds(2);
    wait_until_or_fail(
      poised,
      N,
      setup_deadline,
      "not all waiters reached the pre-prepare race point"
    );

    // Release all waiters into prepare_wait, then immediately publish the
    // predicate and notify. This intentionally avoids waiting until waiters are
    // already registered or blocked, because doing so hides the lost-wakeup
    // race.
    go.store(static_cast<int>(r + 1), std::memory_order_release);
    predicate.store(1, std::memory_order_relaxed);
    notifier.notify_all();

    auto wake_deadline = clock_type::now() + std::chrono::milliseconds(200);
    while(done.load(std::memory_order_acquire) != N) {
      if(clock_type::now() >= wake_deadline) {
        // If the implementation lost the race, at least one waiter can be
        // asleep even though predicate is already true and notification has
        // already happened.
        fail("lost wakeup in predicate/prepare/notify race");
      }
      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter count was nonzero after completed round");
    }
  }

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("waiter count was nonzero after joining all threads");
  }

  return 0;
}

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

  constexpr int ROUNDS = 1000;
  constexpr auto STEP_TIMEOUT = milliseconds(1500);
  constexpr auto GLOBAL_TIMEOUT = seconds(23);

  const auto global_start = steady_clock::now();

  auto check_global_time = [&] {
    if(steady_clock::now() - global_start > GLOBAL_TIMEOUT) {
      fail("global time bound exceeded");
    }
  };

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    // Use capacity 3 so notify_n(2) does not degenerate to notify_all().
    tf::NonblockingNotifier notifier(3);

    // Two logical pieces of work will be published.  Two waiters are already
    // known to exist: one committed waiter and one pre-waiter.  A correct
    // notify_n(2) must make both return.
    std::atomic<int> tokens {0};

    std::atomic<int> phase0 {0};
    std::atomic<int> phase1 {0};
    std::atomic<bool> allow_commit1 {false};

    std::atomic<bool> done0 {false};
    std::atomic<bool> done1 {false};

    std::thread committed_waiter([&] {
      if(tokens.load(std::memory_order_seq_cst) != 0) {
        fail("tokens unexpectedly available before committed waiter starts");
      }

      notifier.prepare_wait(0);
      phase0.store(1, std::memory_order_seq_cst);

      if(tokens.load(std::memory_order_seq_cst) != 0) {
        notifier.cancel_wait(0);
        fail("tokens became available before committed waiter parks");
      }

      notifier.commit_wait(0);

      int old = tokens.fetch_sub(1, std::memory_order_seq_cst);
      if(old <= 0) {
        fail("committed waiter woke without an available token");
      }

      done0.store(true, std::memory_order_seq_cst);
    });

    auto wait_until_or_fail = [&](auto pred, const char* why) {
      const auto start = steady_clock::now();
      while(!pred()) {
        if(steady_clock::now() - start > STEP_TIMEOUT) {
          fail(why);
        }
        check_global_time();
        std::this_thread::yield();
      }
    };

    wait_until_or_fail(
      [&] { return phase0.load(std::memory_order_seq_cst) >= 1; },
      "committed waiter did not prepare"
    );

    // Wait until waiter 0 is truly committed and parked.
    wait_until_or_fail(
      [&] { return notifier.num_waiters() == 1; },
      "waiter 0 did not become a committed waiter"
    );

    std::thread prewaiter([&] {
      if(tokens.load(std::memory_order_seq_cst) != 0) {
        fail("tokens unexpectedly available before prewaiter starts");
      }

      notifier.prepare_wait(1);
      phase1.store(1, std::memory_order_seq_cst);

      if(tokens.load(std::memory_order_seq_cst) != 0) {
        notifier.cancel_wait(1);
        fail("tokens became available before controlled notify_n window");
      }

      // Stay in the pre-wait window while waiter 0 is already committed.
      phase1.store(2, std::memory_order_seq_cst);

      while(!allow_commit1.load(std::memory_order_seq_cst)) {
        check_global_time();
        std::this_thread::yield();
      }

      notifier.commit_wait(1);

      int old = tokens.fetch_sub(1, std::memory_order_seq_cst);
      if(old <= 0) {
        fail("prewaiter woke without an available token");
      }

      done1.store(true, std::memory_order_seq_cst);
    });

    wait_until_or_fail(
      [&] { return phase1.load(std::memory_order_seq_cst) >= 2; },
      "prewaiter did not reach the prepare-to-commit window"
    );

    // At this point the notifier has both:
    //   - one committed waiter on the stack, and
    //   - one pre-waiter not yet committed.
    //
    // notify_n(2) must account for both.  A buggy implementation that consumes
    // only the pre-waiter and then returns leaves the committed waiter asleep.
    tokens.store(2, std::memory_order_seq_cst);
    notifier.notify_n(2);

    allow_commit1.store(true, std::memory_order_seq_cst);

    wait_until_or_fail(
      [&] {
        return done0.load(std::memory_order_seq_cst) &&
               done1.load(std::memory_order_seq_cst);
      },
      "notify_n(2) failed to wake both an existing committed waiter and a prewaiter"
    );

    committed_waiter.join();
    prewaiter.join();

    if(tokens.load(std::memory_order_seq_cst) != 0) {
      fail("not all published tokens were consumed");
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier reports a committed waiter after successful notify_n");
    }
  }

  return 0;
}

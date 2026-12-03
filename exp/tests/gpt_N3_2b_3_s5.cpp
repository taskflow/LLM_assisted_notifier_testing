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
  constexpr auto ROUND_TIMEOUT = milliseconds(5000);
  constexpr auto GLOBAL_TIMEOUT = seconds(23);

  const auto global_start = steady_clock::now();

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(1);

    std::atomic<bool> predicate {false};

    // phase:
    //   0 = waiter not yet prepared
    //   1 = waiter has completed prepare_wait
    //   2 = waiter has rechecked predicate as false and is paused before commit_wait
    std::atomic<int> phase {0};
    std::atomic<bool> allow_recheck {false};
    std::atomic<bool> allow_commit {false};
    std::atomic<bool> done {false};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_seq_cst)) {
        fail("predicate unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);
      phase.store(1, std::memory_order_seq_cst);

      while(!allow_recheck.load(std::memory_order_seq_cst)) {
        std::this_thread::yield();
      }

      // This is the required second predicate check in the two-phase protocol.
      // The main thread does not notify until after this check has observed false.
      if(predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        fail("predicate became true before the controlled notify window");
      }

      // Pause exactly in the window after prepare_wait and after the second
      // predicate check, but before commit_wait.
      phase.store(2, std::memory_order_seq_cst);

      while(!allow_commit.load(std::memory_order_seq_cst)) {
        std::this_thread::yield();
      }

      // A correct notifier must observe that notify_one already consumed this
      // pre-waiter and must return without parking indefinitely.
      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_seq_cst)) {
        fail("commit_wait returned but predicate was not set");
      }

      done.store(true, std::memory_order_seq_cst);
    });

    auto wait_until_or_fail = [&](auto pred, const char* why) {
      const auto start = steady_clock::now();
      while(!pred()) {
        if(steady_clock::now() - start > ROUND_TIMEOUT) {
          fail(why);
        }
        if(steady_clock::now() - global_start > GLOBAL_TIMEOUT) {
          fail("global time bound exceeded");
        }
        std::this_thread::yield();
      }
    };

    wait_until_or_fail(
      [&] { return phase.load(std::memory_order_seq_cst) >= 1; },
      "waiter did not reach prepare_wait"
    );

    allow_recheck.store(true, std::memory_order_seq_cst);

    wait_until_or_fail(
      [&] { return phase.load(std::memory_order_seq_cst) >= 2; },
      "waiter did not reach the prepare_wait-to-commit_wait window"
    );

    // Interleave the notifier call while the waiter is definitely between
    // prepare_wait and commit_wait.
    predicate.store(true, std::memory_order_seq_cst);
    notifier.notify_one();

    allow_commit.store(true, std::memory_order_seq_cst);

    wait_until_or_fail(
      [&] { return done.load(std::memory_order_seq_cst); },
      "lost wakeup: notify_one during pre-wait did not let commit_wait return"
    );

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("notifier reports a committed waiter after successful wake");
    }
  }

  return 0;
}

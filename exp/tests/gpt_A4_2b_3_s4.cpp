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

  constexpr int ROUNDS = 300;
  constexpr auto STAGE_TIMEOUT = milliseconds(1000);
  constexpr auto DONE_TIMEOUT  = milliseconds(1000);

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(1);

    std::atomic<bool> predicate {false};
    std::atomic<int> stage {0};
    std::atomic<bool> done {false};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_seq_cst)) {
        fail("predicate unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);

      if(predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        fail("predicate became true before controlled notifier interleaving");
      }

      // We are now in the critical window after prepare_wait and after the
      // second predicate check, but before commit_wait.
      stage.store(1, std::memory_order_seq_cst);

      while(stage.load(std::memory_order_seq_cst) != 2) {
        std::this_thread::yield();
      }

      // A correct notifier must not block here: notify_one has already observed
      // the prepared waiter and advanced the epoch.
      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        fail("commit_wait returned but predicate was not published");
      }

      notifier.cancel_wait(0);
      done.store(true, std::memory_order_seq_cst);
    });

    const auto stage_deadline = steady_clock::now() + STAGE_TIMEOUT;
    while(stage.load(std::memory_order_seq_cst) != 1) {
      if(steady_clock::now() > stage_deadline) {
        fail("waiter did not reach prepare_wait-to-commit_wait window");
      }
      std::this_thread::yield();
    }

    // Interleave the notifier call exactly while the waiter is between
    // prepare_wait and commit_wait.
    predicate.store(true, std::memory_order_seq_cst);
    notifier.notify_one();

    stage.store(2, std::memory_order_seq_cst);

    const auto done_deadline = steady_clock::now() + DONE_TIMEOUT;
    while(!done.load(std::memory_order_seq_cst)) {
      if(steady_clock::now() > done_deadline) {
        fail("commit_wait blocked after notify_one during prepare/commit window");
      }
      std::this_thread::yield();
    }

    waiter.join();
  }

  return 0;
}

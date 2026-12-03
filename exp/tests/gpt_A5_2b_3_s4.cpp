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

  constexpr int ROUNDS = 300;
  constexpr auto TIMEOUT = std::chrono::seconds(5);

  for(int round = 1; round <= ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(1);

    std::atomic<bool> predicate{false};
    std::atomic<bool> ready_to_commit{false};
    std::atomic<bool> allow_commit{false};
    std::atomic<bool> done{false};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_seq_cst)) {
        fail("predicate unexpectedly true before prepare_wait");
      }

      notifier.prepare_wait(0);

      if(predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(0);
        fail("predicate changed before the intended prepare/commit window");
      }

      // The waiter has completed prepare_wait and has checked the predicate.
      // It is now deliberately held in the window immediately before commit_wait.
      ready_to_commit.store(true, std::memory_order_release);

      while(!allow_commit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      notifier.commit_wait(0);

      if(!predicate.load(std::memory_order_seq_cst)) {
        fail("commit_wait returned but predicate was not visible");
      }

      done.store(true, std::memory_order_release);
    });

    auto start = clock::now();
    while(!ready_to_commit.load(std::memory_order_acquire)) {
      if(clock::now() - start > TIMEOUT) {
        fail("waiter did not reach the prepare_wait-to-commit_wait window");
      }
      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 1) {
      fail("prepare_wait did not register exactly one waiter");
    }

    // This is the targeted interleaving: notify while the waiter is between
    // prepare_wait and commit_wait, after its second predicate check.
    predicate.store(true, std::memory_order_seq_cst);
    notifier.notify_all();

    allow_commit.store(true, std::memory_order_release);

    start = clock::now();
    while(!done.load(std::memory_order_acquire)) {
      if(clock::now() - start > TIMEOUT) {
        fail("commit_wait failed to return after notify in prepare/commit window");
      }
      std::this_thread::yield();
    }

    waiter.join();

    if(notifier.num_waiters() != 0) {
      fail("waiter count was not decremented after commit_wait returned");
    }
  }

  return 0;
}

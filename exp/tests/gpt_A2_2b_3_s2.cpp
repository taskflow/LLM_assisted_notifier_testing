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

bool wait_true_for(
  std::atomic<bool>& flag,
  std::chrono::steady_clock::duration limit
) {
  const auto deadline = std::chrono::steady_clock::now() + limit;
  while(!flag.load(std::memory_order_acquire)) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

}  // namespace

int main() {
  constexpr int ROUNDS = 1;
  const auto timeout = std::chrono::seconds(5);

  for(int round = 1; round <= ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    auto* notifier = new tf::AtomicNotifier(1);

    std::atomic<bool> predicate{false};

    // The waiter sets this after prepare_wait and after it has performed the
    // post-prepare predicate check while predicate is still false.  The main
    // thread then performs notify_one before allowing commit_wait to begin.
    std::atomic<bool> checked_false_after_prepare{false};
    std::atomic<bool> release_to_commit{false};
    std::atomic<bool> entering_commit{false};
    std::atomic<bool> completed_commit{false};

    std::thread waiter([&] {
      if(predicate.load(std::memory_order_seq_cst)) {
        fail("predicate was true before prepare_wait");
      }

      notifier->prepare_wait(0);

      // This is the usual second predicate check in the two-phase protocol.
      // The test deliberately interleaves notify_one after this check but
      // before commit_wait.
      if(predicate.load(std::memory_order_seq_cst)) {
        notifier->cancel_wait(0);
        fail("predicate became true before the intended interleaved notify");
      }

      checked_false_after_prepare.store(true, std::memory_order_release);

      while(!release_to_commit.load(std::memory_order_relaxed)) {
        std::this_thread::yield();
      }

      entering_commit.store(true, std::memory_order_release);
      notifier->commit_wait(0);
      completed_commit.store(true, std::memory_order_release);
    });

    if(!wait_true_for(checked_false_after_prepare, timeout)) {
      fail("waiter did not reach the prepare_wait-to-commit_wait window");
    }

    if(notifier->num_waiters() != 1) {
      fail("prepare_wait did not publish exactly one waiter");
    }

    // Interleave the notifier call in the targeted window: after prepare_wait
    // and the waiter's second predicate check, but before commit_wait.
    predicate.store(true, std::memory_order_seq_cst);
    notifier->notify_one();

    if(notifier->num_waiters() != 1) {
      fail("notify_one changed the waiter count before commit_wait");
    }

    release_to_commit.store(true, std::memory_order_relaxed);

    if(!wait_true_for(entering_commit, timeout)) {
      fail("waiter did not enter commit_wait after being released");
    }

    if(!wait_true_for(completed_commit, timeout)) {
      // A correct AtomicNotifier does not require a second notification here:
      // the epoch change made by notify_one must cause the subsequent
      // commit_wait to return even though the notify happened before the
      // waiter actually blocked.
      notifier->notify_all();

      if(wait_true_for(completed_commit, std::chrono::milliseconds(200))) {
        fail("commit_wait required a second notify after notify_one ran before commit_wait");
      }

      fail("commit_wait blocked after notify_one ran before commit_wait");
    }

    waiter.join();

    if(notifier->num_waiters() != 0) {
      fail("commit_wait returned without removing the waiter");
    }

    delete notifier;
  }

  return 0;
}

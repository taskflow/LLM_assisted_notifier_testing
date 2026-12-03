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

bool run_round(size_t waiters, std::chrono::steady_clock::time_point global_deadline) {

  tf::NonblockingNotifier notifier(waiters);

  std::atomic<bool> start {false};
  std::atomic<bool> go_commit {false};
  std::atomic<bool> abort_setup {false};
  std::atomic<bool> predicate {false};

  std::atomic<size_t> staged {0};
  std::atomic<size_t> done {0};

  std::vector<std::thread> threads;
  threads.reserve(waiters);

  for(size_t wid = 0; wid < waiters; ++wid) {
    threads.emplace_back([&, wid] {

      while(!start.load(std::memory_order_acquire)) {
        if(abort_setup.load(std::memory_order_acquire)) {
          return;
        }
        std::this_thread::yield();
      }

      if(abort_setup.load(std::memory_order_acquire)) {
        return;
      }

      if(predicate.load(std::memory_order_relaxed)) {
        fail("predicate was true before prepare_wait");
      }

      notifier.prepare_wait(wid);

      // Small deterministic skew: keeps the pre-wait population busy and varies
      // ticket/order timing without relying on unbounded random spinning.
      for(size_t k = 0; k < ((wid & 7u) + 1u); ++k) {
        std::this_thread::yield();
      }

      // This is the second predicate check from the documented protocol.
      // Main has not set the predicate yet, so this must be false.
      if(predicate.load(std::memory_order_relaxed)) {
        notifier.cancel_wait(wid);
        fail("predicate became true before the controlled notify window");
      }

      // The waiter is now exactly in the vulnerable window:
      // prepared, second check complete, but not yet committed.
      staged.fetch_add(1, std::memory_order_acq_rel);

      while(!go_commit.load(std::memory_order_acquire)) {
        if(abort_setup.load(std::memory_order_acquire)) {
          notifier.cancel_wait(wid);
          return;
        }
        std::this_thread::yield();
      }

      if(abort_setup.load(std::memory_order_acquire)) {
        notifier.cancel_wait(wid);
        return;
      }

      notifier.commit_wait(wid);

      if(!predicate.load(std::memory_order_relaxed)) {
        fail("commit_wait returned while predicate was false");
      }

      done.fetch_add(1, std::memory_order_acq_rel);
    });
  }

  start.store(true, std::memory_order_release);

  const auto setup_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(6);

  while(staged.load(std::memory_order_acquire) != waiters) {
    const auto now = std::chrono::steady_clock::now();
    if(now > setup_deadline || now > global_deadline) {
      // This is an inconclusive setup/scheduling failure, not notifier evidence.
      // Cleanly cancel any prepared waiters and stop testing.
      abort_setup.store(true, std::memory_order_release);
      go_commit.store(true, std::memory_order_release);
      notifier.notify_all();
      for(auto& t : threads) {
        if(t.joinable()) {
          t.join();
        }
      }
      return false;
    }
    std::this_thread::yield();
  }

  // Simulate the classic race: the notifying side changes the predicate after
  // the waiter has performed its second false check, but before commit_wait.
  predicate.store(true, std::memory_order_relaxed);

  // Exercise notify_one's pre-waiter path.  Since every waiter is still in the
  // pre-wait stage, each notification should advance exactly one pending ticket.
  for(size_t i = 0; i < waiters; ++i) {
    notifier.notify_one();
  }

  // Now let all waiters enter commit_wait.  A correct implementation observes
  // that each ticket has already been notified and returns without parking.
  go_commit.store(true, std::memory_order_release);

  const auto done_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(6);

  size_t spins = 0;
  while(done.load(std::memory_order_acquire) != waiters) {
    if(std::chrono::steady_clock::now() > done_deadline) {
      fail("lost wakeup: notified pre-waiters did not return from commit_wait");
    }

    if((++spins & 1023u) == 0u) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }

  for(auto& t : threads) {
    if(t.joinable()) {
      t.join();
    }
  }

  return true;
}

}  // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();

  size_t waiters = hc ? static_cast<size_t>(hc) * 4u : 32u;
  if(waiters < 16u) {
    waiters = 16u;
  }
  if(waiters > 64u) {
    waiters = 64u;
  }

  constexpr int MAX_ROUNDS = 256;
  const auto global_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(18);

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() > global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    if(!run_round(waiters, global_deadline)) {
      break;
    }
  }

  return 0;
}

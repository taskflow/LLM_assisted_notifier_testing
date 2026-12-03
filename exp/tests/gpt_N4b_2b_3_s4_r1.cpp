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

  // The previous test only checked that commit_wait returned after a notification
  // had already been issued to a pre-waiter.  That cannot distinguish a correct
  // pre-wait wakeup from a broken commit_wait that simply returns even when no
  // notification happened.  This test first verifies the negative case:
  // after prepare_wait and a false second predicate check, commit_wait must not
  // return until a notifier actually runs.
  constexpr int WAITERS = 8;
  constexpr int MAX_ROUNDS = 300;
  constexpr auto TOTAL_BUDGET = std::chrono::seconds(22);
  constexpr auto START_TIMEOUT = std::chrono::seconds(3);
  constexpr auto RELEASE_TIMEOUT = std::chrono::seconds(5);
  constexpr auto PRE_NOTIFY_PROBE = std::chrono::milliseconds(20);

  const auto stop_time = clock::now() + TOTAL_BUDGET;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(clock::now() >= stop_time) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(WAITERS);

    std::atomic<bool> predicate {false};
    std::atomic<bool> allow_commit {false};

    std::atomic<int> prepared {0};
    std::atomic<int> calling_commit {0};
    std::atomic<int> returned {0};

    std::vector<std::thread> threads;
    threads.reserve(WAITERS);

    for(int wid = 0; wid < WAITERS; ++wid) {
      threads.emplace_back([&, wid] {
        if(predicate.load(std::memory_order_seq_cst)) {
          fail("predicate unexpectedly true before prepare_wait");
        }

        notifier.prepare_wait(static_cast<size_t>(wid));

        // Required second predicate check in the two-phase protocol.
        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(static_cast<size_t>(wid));
          fail("predicate changed before commit_wait was allowed");
        }

        prepared.fetch_add(1, std::memory_order_seq_cst);

        while(!allow_commit.load(std::memory_order_seq_cst)) {
          std::this_thread::yield();
        }

        calling_commit.fetch_add(1, std::memory_order_seq_cst);

        // With predicate still false and with no notify having occurred,
        // a correct implementation must park here.
        notifier.commit_wait(static_cast<size_t>(wid));

        if(!predicate.load(std::memory_order_seq_cst)) {
          fail("commit_wait returned before any notification while predicate was false");
        }

        returned.fetch_add(1, std::memory_order_seq_cst);
      });
    }

    auto deadline = clock::now() + START_TIMEOUT;
    while(prepared.load(std::memory_order_seq_cst) != WAITERS) {
      if(clock::now() > deadline) {
        fail("not all waiters reached the prepared pre-wait state");
      }
      std::this_thread::yield();
    }

    allow_commit.store(true, std::memory_order_seq_cst);

    deadline = clock::now() + START_TIMEOUT;
    while(calling_commit.load(std::memory_order_seq_cst) == 0) {
      if(clock::now() > deadline) {
        fail("no waiter reached commit_wait");
      }
      std::this_thread::yield();
    }

    // Give the waiter threads a real opportunity to execute commit_wait before
    // the release notification.  A broken implementation that treats the
    // unnotified epoch equality case as already-notified will usually fail here.
    std::this_thread::sleep_for(PRE_NOTIFY_PROBE);

    if(returned.load(std::memory_order_seq_cst) != 0) {
      fail("commit_wait returned before notify_all");
    }

    predicate.store(true, std::memory_order_seq_cst);
    notifier.notify_all();

    deadline = clock::now() + RELEASE_TIMEOUT;
    while(returned.load(std::memory_order_seq_cst) != WAITERS) {
      if(clock::now() > deadline) {
        fail("waiters did not return after notify_all");
      }
      std::this_thread::yield();
    }

    for(auto& t : threads) {
      t.join();
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter remained committed after notify_all");
    }
  }

  return 0;
}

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

using Clock = std::chrono::steady_clock;

inline void pause_a_little(unsigned n) {
  for(unsigned i=0; i<n; ++i) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
  }
}

template <typename Pred>
bool wait_until(Pred pred, Clock::time_point deadline) {
  unsigned spins = 0;
  while(!pred()) {
    if(Clock::now() >= deadline) {
      return false;
    }
    if((++spins & 0x3ffu) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

void run_racing_notify_all_stress() {

  // The previous test waited until every worker was already a committed waiter
  // before notifying.  That removes the interesting race: notify must overlap
  // the prepare_wait -> predicate recheck -> commit_wait window.
  //
  // This test keeps a fixed set of worker threads and repeatedly releases the
  // notifier and waiters at nearly the same time.  Some notifications happen
  // before prepare_wait, some during the pre-wait interval, and some during
  // commit_wait.  A correct implementation must never lose the wakeup: after
  // predicate=true and notify_all(), every worker must either observe the
  // predicate and cancel, be released as a pre-waiter, or be unparked as a
  // committed waiter.

  constexpr std::size_t N = 64;
  constexpr int MAX_ROUNDS = 12000;

  tf::NonblockingNotifier notifier(N);

  std::atomic<bool> predicate {false};
  std::atomic<bool> stop {false};

  std::atomic<int> round {-1};
  std::atomic<int> go {-1};
  std::atomic<int> notify_round {-1};
  std::atomic<int> notify_done {-1};

  std::atomic<int> ready {0};
  std::atomic<int> done {0};

  std::thread notifying_thread([&] {
    for(int r=0; r<MAX_ROUNDS; ++r) {
      while(!stop.load(std::memory_order_acquire) &&
            notify_round.load(std::memory_order_acquire) < r) {
        std::this_thread::yield();
      }
      if(stop.load(std::memory_order_acquire)) {
        return;
      }

      // Vary the relative timing so notify_all sometimes beats the waiters to
      // prepare_wait and sometimes collides with their prepare/commit path.
      pause_a_little(static_cast<unsigned>((r * 13u) & 0x7fu));

      predicate.store(true, std::memory_order_seq_cst);
      notifier.notify_all();

      notify_done.store(r, std::memory_order_release);
    }
  });

  std::vector<std::thread> workers;
  workers.reserve(N);

  for(std::size_t wid=0; wid<N; ++wid) {
    workers.emplace_back([&, wid] {
      for(int r=0; r<MAX_ROUNDS; ++r) {
        while(!stop.load(std::memory_order_acquire) &&
              round.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }
        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // This first check is intentionally before the round's notification.
        // The main thread waits for all workers to pass this point before it
        // releases the notifier.
        if(predicate.load(std::memory_order_seq_cst)) {
          fail("predicate was already true at the beginning of a round");
        }

        ready.fetch_add(1, std::memory_order_release);

        while(!stop.load(std::memory_order_acquire) &&
              go.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }
        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // Spread the workers across the vulnerable interval.
        pause_a_little(static_cast<unsigned>(((wid + 1u) * 17u + static_cast<unsigned>(r)) & 0x7fu));

        notifier.prepare_wait(wid);

        // There must be no synchronization inserted between prepare_wait and
        // this predicate recheck; this is the race the notifier protocol is
        // supposed to make safe.
        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(wid);
          done.fetch_add(1, std::memory_order_release);
          continue;
        }

        notifier.commit_wait(wid);
        done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto global_deadline = Clock::now() + std::chrono::seconds(24);

  for(int r=0; r<MAX_ROUNDS; ++r) {
    if(Clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    predicate.store(false, std::memory_order_seq_cst);
    ready.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    round.store(r, std::memory_order_release);

    if(!wait_until(
         [&] { return ready.load(std::memory_order_acquire) == static_cast<int>(N); },
         Clock::now() + std::chrono::seconds(3))) {
      stop.store(true, std::memory_order_release);
      notifier.notify_all();
      fail("workers did not reach the pre-notification barrier");
    }

    // Alternate launch order.  The important point is that we do NOT wait for
    // num_waiters()==N; doing so would serialize past the race.
    switch(r % 4) {
      case 0:
        notify_round.store(r, std::memory_order_release);
        go.store(r, std::memory_order_release);
        break;
      case 1:
        go.store(r, std::memory_order_release);
        notify_round.store(r, std::memory_order_release);
        break;
      case 2:
        notify_round.store(r, std::memory_order_release);
        pause_a_little(64);
        go.store(r, std::memory_order_release);
        break;
      default:
        go.store(r, std::memory_order_release);
        pause_a_little(64);
        notify_round.store(r, std::memory_order_release);
        break;
    }

    const auto round_deadline = Clock::now() + std::chrono::seconds(3);

    if(!wait_until(
         [&] { return notify_done.load(std::memory_order_acquire) >= r; },
         round_deadline)) {
      stop.store(true, std::memory_order_release);
      notifier.notify_all();
      fail("notifying thread did not complete notify_all");
    }

    if(!wait_until(
         [&] { return done.load(std::memory_order_acquire) == static_cast<int>(N); },
         round_deadline)) {

      // If a wakeup was lost, a cleanup notify_all should release the stuck
      // committed waiters.  Either way, the timeout itself is the observed bug:
      // after predicate=true and notify_all(), all workers should have returned.
      std::size_t stuck_waiters = notifier.num_waiters();
      (void)stuck_waiters;

      notifier.notify_all();

      wait_until(
        [&] { return done.load(std::memory_order_acquire) == static_cast<int>(N); },
        Clock::now() + std::chrono::seconds(2)
      );

      stop.store(true, std::memory_order_release);
      notifier.notify_all();
      fail("lost wakeup while notify_all raced with prepare_wait/commit_wait");
    }

    if(notifier.num_waiters() != 0) {
      stop.store(true, std::memory_order_release);
      notifier.notify_all();
      fail("waiters remained after all workers completed the round");
    }
  }

  stop.store(true, std::memory_order_release);
  notifier.notify_all();

  notifying_thread.join();
  for(auto& t : workers) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("waiters remained after stress test shutdown");
  }
}

}  // namespace

int main() {
  run_racing_notify_all_stress();
  return 0;
}

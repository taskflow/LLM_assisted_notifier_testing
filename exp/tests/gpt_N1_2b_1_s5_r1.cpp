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

using clock_type = std::chrono::steady_clock;

constexpr size_t NWAITERS = 32;
constexpr size_t MAX_ROUNDS = 20000;

void check_timeout(clock_type::time_point deadline, const char* why) {
  if(clock_type::now() >= deadline) {
    fail(why);
  }
}

void bounded_pause(size_t n) {
  for(size_t i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

// This test intentionally does NOT wait until all threads are committed
// waiters before notifying.  The original test mostly exercised the easy
// "already parked" path and avoided the important race:
//
//   waiter:   check predicate false; prepare_wait(); re-check; commit_wait()
//   notifier: predicate true; notify_all()
//
// A lost wakeup occurs if the notifier misses the pre-wait publication and the
// waiter also misses the predicate update.  A correct event-count/notifier must
// make that impossible.  This stress test repeatedly releases all waiters from
// a start gate and immediately performs the predicate update plus notify_all,
// so many iterations land in the check/prepare/recheck window.
void run_racing_predicate_test() {

  tf::NonblockingNotifier notifier(NWAITERS);

  std::atomic<uint64_t> epoch {0};

  // Round gate.  At the beginning of round r, all waiters wait until
  // release_round == r + 1, then they execute the two-phase wait protocol.
  std::atomic<uint64_t> release_round {0};

  // Main advances this only after every waiter has completed the previous
  // round.  It prevents a waiter from running ahead into the next round.
  std::atomic<uint64_t> begin_round {0};

  std::atomic<size_t> at_start_line {0};
  std::atomic<size_t> completed {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> threads;
  threads.reserve(NWAITERS);

  for(size_t wid = 0; wid < NWAITERS; ++wid) {
    threads.emplace_back([&, wid] {
      uint64_t seen = 0;

      for(uint64_t r = 0; r < MAX_ROUNDS; ++r) {

        while(begin_round.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          begin_round.wait(begin_round.load(std::memory_order_relaxed),
                           std::memory_order_relaxed);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        uint64_t e = epoch.load(std::memory_order_seq_cst);
        if(e != seen || e != r) {
          fail("round/epoch bookkeeping mismatch");
        }

        at_start_line.fetch_add(1, std::memory_order_acq_rel);

        while(release_round.load(std::memory_order_acquire) != r + 1) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          release_round.wait(r, std::memory_order_relaxed);
        }

        // Give the notifier a good chance to run between the predicate check
        // and prepare_wait on some threads, while others reach prepare_wait or
        // commit_wait first.  All of these interleavings are legal and must not
        // lose the notification.
        if(((r + wid) & 3u) == 0u) {
          std::this_thread::yield();
        }
        else {
          bounded_pause(((r * 13u + wid * 7u) & 31u));
        }

        while(epoch.load(std::memory_order_seq_cst) == seen) {
          notifier.prepare_wait(wid);

          // Widen the prepare/re-check race window.  A correct implementation
          // relies on the notifier's synchronization here; this must still be
          // safe.
          if(((r + wid) & 7u) == 1u) {
            std::this_thread::yield();
          }
          else {
            bounded_pause(((r + wid) & 15u));
          }

          if(epoch.load(std::memory_order_seq_cst) == seen) {
            notifier.commit_wait(wid);
          }
          else {
            notifier.cancel_wait(wid);
          }
        }

        uint64_t now = epoch.load(std::memory_order_seq_cst);
        if(now != r + 1) {
          fail("waiter observed skipped epoch");
        }

        seen = now;
        completed.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto stop_time = clock_type::now() + std::chrono::seconds(20);

  uint64_t rounds_run = 0;

  for(uint64_t r = 0; r < MAX_ROUNDS; ++r) {

    if(clock_type::now() >= stop_time) {
      break;
    }

    std::fprintf(stderr, "ROUND %llu\n", static_cast<unsigned long long>(r));
    std::fflush(stderr);

    const size_t expected_start = static_cast<size_t>((r + 1) * NWAITERS);
    const size_t expected_done  = static_cast<size_t>((r + 1) * NWAITERS);

    {
      auto deadline = clock_type::now() + std::chrono::seconds(3);
      while(at_start_line.load(std::memory_order_acquire) < expected_start) {
        check_timeout(deadline, "timeout waiting for waiters at start line");
        std::this_thread::yield();
      }
    }

    // Open the gate first, then immediately update the predicate and notify.
    // This avoids adding a happens-before edge from the predicate store to the
    // waiter through the gate, preserving the notifier race we want to test.
    release_round.store(r + 1, std::memory_order_release);
    release_round.notify_all();

    // Vary the exact timing so some rounds notify before prepare_wait, some
    // during prepare_wait, and some after commit_wait.
    switch(r & 7u) {
      case 0:
      case 3:
        break;
      case 1:
      case 5:
        bounded_pause(16);
        break;
      case 2:
      case 6:
        std::this_thread::yield();
        break;
      default:
        bounded_pause(64);
        break;
    }

    epoch.store(r + 1, std::memory_order_seq_cst);
    notifier.notify_all();

    {
      auto deadline = clock_type::now() + std::chrono::seconds(3);
      while(completed.load(std::memory_order_acquire) < expected_done) {
        check_timeout(deadline, "timeout waiting for notified waiters");
        std::this_thread::yield();
      }
    }

    begin_round.store(r + 1, std::memory_order_release);
    begin_round.notify_all();

    ++rounds_run;
  }

  stop.store(true, std::memory_order_release);
  begin_round.fetch_add(1, std::memory_order_acq_rel);
  release_round.fetch_add(1, std::memory_order_acq_rel);
  epoch.fetch_add(1, std::memory_order_seq_cst);

  begin_round.notify_all();
  release_round.notify_all();
  notifier.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(rounds_run == 0) {
    fail("no rounds executed");
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still has committed waiters after shutdown");
  }
}

}  // namespace

int main() {
  run_racing_predicate_test();
  return 0;
}

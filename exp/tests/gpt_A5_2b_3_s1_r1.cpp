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

inline void small_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

}  // namespace

int main() {
  using namespace std::chrono_literals;

  constexpr int ROUNDS = 2000;
  constexpr int ATTEMPTS_PER_ROUND = 256;

  // Leave time for a bounded stuck-wait diagnosis before the harness timeout.
  const auto test_start = clock_type::now();
  const auto start_no_new_attempts = test_start + 20s;

  tf::AtomicNotifier notifier(1);

  // The predicate is intentionally accessed with relaxed operations.  The
  // notifier protocol is supposed to provide the Dekker-style ordering via the
  // fences in prepare_wait/notify_one.
  alignas(64) std::atomic<int> predicate{0};

  std::atomic<int> start_seq{0};
  std::atomic<int> checked_false{0};
  std::atomic<int> entering_commit{0};
  std::atomic<int> waiter_done{0};
  std::atomic<int> notifier_done{0};
  std::atomic<bool> stop{false};

  std::thread waiter([&] {
    for(int seq = 1; ; ++seq) {
      while(!stop.load(std::memory_order_acquire) &&
            start_seq.load(std::memory_order_acquire) < seq) {
        std::this_thread::yield();
      }

      if(stop.load(std::memory_order_acquire)) {
        break;
      }

      if(predicate.load(std::memory_order_relaxed) != 0) {
        fail("predicate was already true before the waiter announced its false check");
      }

      // Let the notifier race with prepare_wait and the second predicate load.
      checked_false.store(seq, std::memory_order_relaxed);

      // Vary the exact timing a little.  This increases the chance that
      // notify_one's state load races with prepare_wait's waiter-count update.
      small_delay(static_cast<unsigned>((seq * 17u) & 31u));

      notifier.prepare_wait(0);

      if(predicate.load(std::memory_order_relaxed) == 0) {
        // If notify_one has already run, a correct implementation must have
        // either made the predicate visible here or advanced the notifier epoch.
        // Otherwise this commit_wait can block forever.
        entering_commit.store(seq, std::memory_order_release);
        notifier.commit_wait(0);
      }
      else {
        notifier.cancel_wait(0);
      }

      waiter_done.store(seq, std::memory_order_release);
    }
  });

  std::thread notifier_thread([&] {
    for(int seq = 1; ; ++seq) {
      while(!stop.load(std::memory_order_acquire) &&
            start_seq.load(std::memory_order_acquire) < seq) {
        std::this_thread::yield();
      }

      if(stop.load(std::memory_order_acquire)) {
        break;
      }

      while(!stop.load(std::memory_order_acquire) &&
            checked_false.load(std::memory_order_relaxed) != seq) {
        std::this_thread::yield();
      }

      if(stop.load(std::memory_order_acquire)) {
        break;
      }

      predicate.store(1, std::memory_order_relaxed);
      notifier.notify_one();
      notifier_done.store(seq, std::memory_order_release);
    }
  });

  int seq = 0;

  for(int round = 1; round <= ROUNDS; ++round) {
    if(clock_type::now() >= start_no_new_attempts) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(int attempt = 0; attempt < ATTEMPTS_PER_ROUND; ++attempt) {
      if(clock_type::now() >= start_no_new_attempts) {
        break;
      }

      ++seq;

      if(notifier.num_waiters() != 0) {
        fail("waiter count was nonzero before starting an attempt");
      }

      predicate.store(0, std::memory_order_relaxed);
      checked_false.store(0, std::memory_order_relaxed);
      entering_commit.store(0, std::memory_order_relaxed);
      waiter_done.store(0, std::memory_order_relaxed);
      notifier_done.store(0, std::memory_order_relaxed);

      const auto attempt_start = clock_type::now();
      bool saw_commit = false;
      clock_type::time_point commit_seen_at{};

      start_seq.store(seq, std::memory_order_release);

      for(;;) {
        const bool wd = waiter_done.load(std::memory_order_acquire) == seq;
        const bool nd = notifier_done.load(std::memory_order_acquire) == seq;

        if(wd && nd) {
          break;
        }

        const auto now = clock_type::now();

        if(entering_commit.load(std::memory_order_acquire) == seq) {
          if(!saw_commit) {
            saw_commit = true;
            commit_seen_at = now;
          }

          // Once notify_one has completed and the waiter is known to have
          // entered commit_wait, a correct implementation should not leave the
          // waiter parked.  Use a generous timeout to avoid blaming ordinary
          // scheduling delay.
          if(nd && !wd && now - commit_seen_at > 2s) {
            fail("commit_wait blocked after notify_one raced with prepare_wait");
          }
        }

        if(now - attempt_start > 6s) {
          fail("attempt did not complete within the bounded wait");
        }

        std::this_thread::yield();
      }

      if(notifier.num_waiters() != 0) {
        fail("waiter count was not cleared after a completed attempt");
      }
    }
  }

  stop.store(true, std::memory_order_release);
  start_seq.store(seq + 1, std::memory_order_release);
  checked_false.store(seq + 1, std::memory_order_release);

  waiter.join();
  notifier_thread.join();

  if(notifier.num_waiters() != 0) {
    fail("waiter count was nonzero at test shutdown");
  }

  return 0;
}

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

using Clock = std::chrono::steady_clock;

template <typename P>
bool wait_until(P&& pred, Clock::time_point deadline) {
  int spins = 0;
  while(!pred()) {
    if(Clock::now() >= deadline) {
      return false;
    }
    if((++spins & 63) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

inline void burn(unsigned n) {
  for(unsigned k=0; k<n; ++k) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  size_t N = hc ? static_cast<size_t>(hc) : 8u;
  if(N < 4) {
    N = 4;
  }
  if(N > 32) {
    N = 32;
  }

  constexpr int MAX_ROUNDS = 200000;

  tf::AtomicNotifier notifier(N);

  std::atomic<bool> predicate {false};

  std::atomic<int> start_round {0};
  std::atomic<int> release_round {0};
  std::atomic<int> ready_count {0};
  std::atomic<int> done_count {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t i=0; i<N; ++i) {
    threads.emplace_back([&, i] {
      for(int r=1; ; ++r) {
        int sr = start_round.load(std::memory_order_acquire);
        while(sr < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          start_round.wait(sr, std::memory_order_relaxed);
          sr = start_round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire) || r > MAX_ROUNDS) {
          return;
        }

        if(sr != r) {
          fail("round controller advanced unexpectedly");
        }

        // This is the first predicate check from the documented protocol.
        // The controller has reset predicate before publishing start_round.
        if(predicate.load(std::memory_order_relaxed)) {
          fail("predicate was true at start of waiter protocol");
        }

        ready_count.fetch_add(1, std::memory_order_acq_rel);

        // Spin on a deliberately relaxed gate.  This keeps all waiters poised
        // immediately before prepare_wait, so the controller can race the
        // predicate store + notify against waiter publication.
        int rr = release_round.load(std::memory_order_relaxed);
        int spins = 0;
        while(rr < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          if((++spins & 255) == 0) {
            std::this_thread::yield();
          }
          rr = release_round.load(std::memory_order_relaxed);
        }

        // Spread the waiters slightly so notify_all races with some waiters
        // before prepare_wait, some inside prepare_wait, and some after it.
        unsigned jitter =
          static_cast<unsigned>(((static_cast<unsigned>(r) * 1103515245u) ^
                                 (static_cast<unsigned>(i) * 2654435761u)) &
                                1023u);
        burn(jitter);

        notifier.prepare_wait(i);

        // This is the second predicate check from the documented protocol.
        // With a correct notifier, either this sees true and we cancel, or
        // notify_all observes our waiter count and wakes commit_wait.
        if(predicate.load(std::memory_order_relaxed)) {
          notifier.cancel_wait(i);
        }
        else {
          notifier.commit_wait(i);
        }

        done_count.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto overall_deadline = Clock::now() + std::chrono::seconds(23);
  int completed_rounds = 0;

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    if(Clock::now() + std::chrono::seconds(3) >= overall_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    if(notifier.num_waiters() != 0) {
      fail("waiter count nonzero at start of round");
    }

    predicate.store(false, std::memory_order_relaxed);
    ready_count.store(0, std::memory_order_release);
    done_count.store(0, std::memory_order_release);

    start_round.store(r, std::memory_order_release);
    start_round.notify_all();

    auto deadline = Clock::now() + std::chrono::seconds(2);

    if(!wait_until([&] {
      return ready_count.load(std::memory_order_acquire) == static_cast<int>(N);
    }, deadline)) {
      fail("not all threads reached pre-prepare race point");
    }

    // Release the waiters and then race the predicate store + notification
    // against their prepare_wait + second predicate check.
    release_round.store(r, std::memory_order_relaxed);

    unsigned controller_jitter =
      static_cast<unsigned>((static_cast<unsigned>(r) * 2246822519u) & 2047u);
    burn(controller_jitter);

    predicate.store(true, std::memory_order_relaxed);
    notifier.notify_all();

    deadline = Clock::now() + std::chrono::seconds(2);

    if(!wait_until([&] {
      return done_count.load(std::memory_order_acquire) == static_cast<int>(N);
    }, deadline)) {
      if(notifier.num_waiters() != 0) {
        fail("lost wakeup: waiter slept after predicate was signaled");
      }
      fail("workers did not complete after notification");
    }

    if(done_count.load(std::memory_order_acquire) != static_cast<int>(N)) {
      fail("wrong number of workers completed");
    }

    if(!wait_until([&] {
      return notifier.num_waiters() == 0;
    }, Clock::now() + std::chrono::milliseconds(100))) {
      fail("waiter count nonzero after completed round");
    }

    completed_rounds = r;
  }

  stop.store(true, std::memory_order_release);

  start_round.store(completed_rounds + 1, std::memory_order_release);
  start_round.notify_all();

  release_round.store(completed_rounds + 1, std::memory_order_relaxed);

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("waiter count nonzero at shutdown");
  }

  return 0;
}

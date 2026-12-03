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

#include <pthread.h>
#include <signal.h>

namespace {

using Clock = std::chrono::steady_clock;

constexpr int NUM_WAITERS = 32;
constexpr int MAX_ROUNDS  = 100000;

std::atomic<bool> signaler_done {false};
std::atomic<bool> signaler_active {false};

void slow_signal_handler(int) noexcept {
  volatile unsigned x = 0;
  for(unsigned i = 0; i < 50000; ++i) {
    x = x + i;
  }
  (void)x;
}

template <typename P>
bool wait_until(P&& pred, Clock::time_point deadline) {
  while(!pred()) {
    if(Clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

}  // namespace

int main() {

  struct sigaction sa {};
  sa.sa_handler = slow_signal_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  if(sigaction(SIGUSR1, &sa, nullptr) != 0) {
    fail("sigaction failed");
  }

  const pthread_t main_thread = pthread_self();

  std::thread signaler([&] {
    while(!signaler_done.load(std::memory_order_relaxed)) {
      if(signaler_active.load(std::memory_order_relaxed)) {
        pthread_kill(main_thread, SIGUSR1);
        std::this_thread::sleep_for(std::chrono::microseconds(1));
      }
      else {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
    }
  });

  tf::AtomicNotifier notifier(NUM_WAITERS);

  std::atomic<int> current_round {0};
  std::atomic<int> prepared {0};
  std::atomic<int> entered_commit {0};
  std::atomic<int> woke {0};
  std::atomic<bool> allow_commit {false};
  std::atomic<bool> stop_workers {false};

  std::vector<std::thread> workers;
  workers.reserve(NUM_WAITERS);

  for(int id = 0; id < NUM_WAITERS; ++id) {
    workers.emplace_back([&, id] {
      int round = 1;

      while(true) {
        while(current_round.load(std::memory_order_acquire) < round) {
          if(stop_workers.load(std::memory_order_acquire)) {
            return;
          }
          int seen = current_round.load(std::memory_order_relaxed);
          current_round.wait(seen, std::memory_order_relaxed);
        }

        if(stop_workers.load(std::memory_order_acquire)) {
          return;
        }

        notifier.prepare_wait(static_cast<size_t>(id));
        prepared.fetch_add(1, std::memory_order_seq_cst);
        prepared.notify_one();

        while(!allow_commit.load(std::memory_order_acquire)) {
          if(stop_workers.load(std::memory_order_acquire)) {
            notifier.cancel_wait(static_cast<size_t>(id));
            return;
          }
          allow_commit.wait(false, std::memory_order_relaxed);
        }

        entered_commit.fetch_add(1, std::memory_order_seq_cst);
        entered_commit.notify_one();

        notifier.commit_wait(static_cast<size_t>(id));

        woke.fetch_add(1, std::memory_order_seq_cst);
        woke.notify_one();

        ++round;
      }
    });
  }

  const auto global_deadline = Clock::now() + std::chrono::seconds(22);

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    if(Clock::now() + std::chrono::seconds(3) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_seq_cst);
    entered_commit.store(0, std::memory_order_seq_cst);
    woke.store(0, std::memory_order_seq_cst);
    allow_commit.store(false, std::memory_order_release);

    current_round.store(round, std::memory_order_release);
    current_round.notify_all();

    if(!wait_until([&] {
          return prepared.load(std::memory_order_seq_cst) == NUM_WAITERS &&
                 notifier.num_waiters() == static_cast<size_t>(NUM_WAITERS);
        }, Clock::now() + std::chrono::seconds(2))) {
      fail("not all waiters prepared before timeout");
    }

    allow_commit.store(true, std::memory_order_release);
    allow_commit.notify_all();

    if(!wait_until([&] {
          return entered_commit.load(std::memory_order_seq_cst) == NUM_WAITERS;
        }, Clock::now() + std::chrono::seconds(2))) {
      fail("not all waiters entered commit_wait before timeout");
    }

    // Give every worker that has entered commit_wait time to actually block in
    // the committed waiter state before the first notification.
    std::this_thread::sleep_for(std::chrono::milliseconds(1));

    if(woke.load(std::memory_order_seq_cst) != 0) {
      fail("waiter woke before notification");
    }

    // Keep SIGUSR1 pending around notify_one calls.  A buggy implementation
    // that notifies before publishing the epoch change can then be interrupted
    // in exactly the lost-wakeup window.
    signaler_active.store(true, std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::microseconds(100));

    for(int k = 1; k <= NUM_WAITERS; ++k) {
      notifier.notify_one();

      const int expected_at_least = k;
      if(!wait_until([&] {
            return woke.load(std::memory_order_seq_cst) >= expected_at_least;
          }, Clock::now() + std::chrono::seconds(1))) {
        fail("notify_one did not wake the expected waiter before timeout");
      }

      if(woke.load(std::memory_order_seq_cst) > NUM_WAITERS) {
        fail("too many waiters reported wakeup");
      }
    }

    signaler_active.store(false, std::memory_order_relaxed);

    if(woke.load(std::memory_order_seq_cst) != NUM_WAITERS) {
      fail("wrong number of waiters woke");
    }

    if(!wait_until([&] {
          return notifier.num_waiters() == 0;
        }, Clock::now() + std::chrono::seconds(1))) {
      fail("waiter count did not return to zero");
    }
  }

  stop_workers.store(true, std::memory_order_release);
  current_round.notify_all();
  allow_commit.store(true, std::memory_order_release);
  allow_commit.notify_all();

  for(auto& worker : workers) {
    worker.join();
  }

  signaler_active.store(false, std::memory_order_relaxed);
  signaler_done.store(true, std::memory_order_relaxed);
  signaler.join();

  return 0;
}

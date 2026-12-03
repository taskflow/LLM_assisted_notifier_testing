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

constexpr int WAITERS  = 64;
constexpr int CHURNERS = 8;
constexpr int ROUNDS   = 600;

constexpr auto SETUP_TIMEOUT = std::chrono::seconds(5);
constexpr auto DONE_TIMEOUT  = std::chrono::seconds(2);
constexpr auto MAX_RUNTIME   = std::chrono::seconds(23);

template <typename Pred>
bool wait_until(Pred&& pred, std::chrono::steady_clock::time_point deadline) {
  unsigned spins = 0;
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }

    if((++spins & 0x3ffu) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

}  // namespace

int main() {
  // The earlier test forced notify_one to occur between prepare_wait and
  // commit_wait.  That is not the vulnerable interleaving: commit_wait can
  // simply observe the advanced epoch and return without ever blocking.
  //
  // The race is when a waiter is already blocked in atomic::wait and
  // notify_one performs atomic::notify_one before publishing the epoch change.
  // If the woken waiter runs while the value is still unchanged, it can go back
  // to sleep, and the later epoch change is not accompanied by a wakeup.
  //
  // This test therefore keeps real waiters blocked, releases many notifiers at
  // once, and runs short-lived prepare/cancel churners to make the CAS in
  // notify_one fail/retry, widening the notify-before-epoch-change window.

  tf::AtomicNotifier notifier(WAITERS + CHURNERS);

  std::atomic<int> command{0};
  std::atomic<int> entered{0};
  std::atomic<int> done{0};

  std::atomic<int> notify_round{0};
  std::atomic<int> notify_done{0};

  std::atomic<int> churn_round{0};
  std::atomic<int> churn_stop{0};
  std::atomic<int> churn_done{0};

  std::atomic<bool> shutdown{false};

  std::vector<std::thread> threads;
  threads.reserve(WAITERS + WAITERS + CHURNERS);

  for(int i = 0; i < WAITERS; ++i) {
    threads.emplace_back([&, i] {
      for(int round = 1; round <= ROUNDS; ++round) {
        while(command.load(std::memory_order_acquire) < round) {
          if(shutdown.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        notifier.prepare_wait(static_cast<size_t>(i));
        entered.fetch_add(1, std::memory_order_release);

        notifier.commit_wait(static_cast<size_t>(i));
        done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  for(int i = 0; i < WAITERS; ++i) {
    threads.emplace_back([&] {
      for(int round = 1; round <= ROUNDS; ++round) {
        while(notify_round.load(std::memory_order_acquire) < round) {
          if(shutdown.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        notifier.notify_one();
        notify_done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  for(int c = 0; c < CHURNERS; ++c) {
    threads.emplace_back([&, c] {
      const size_t slot = static_cast<size_t>(WAITERS + c);

      for(int round = 1; round <= ROUNDS; ++round) {
        while(churn_round.load(std::memory_order_acquire) < round) {
          if(shutdown.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        unsigned k = 0;
        while(churn_stop.load(std::memory_order_acquire) < round) {
          notifier.prepare_wait(slot);
          notifier.cancel_wait(slot);

          if((++k & 0xffu) == 0) {
            std::this_thread::yield();
          }

          if(shutdown.load(std::memory_order_acquire)) {
            return;
          }
        }

        churn_done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto test_start = std::chrono::steady_clock::now();

  int completed_rounds = 0;

  for(int round = 1; round <= ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    const auto setup_deadline = std::chrono::steady_clock::now() + SETUP_TIMEOUT;

    command.store(round, std::memory_order_release);

    if(!wait_until(
         [&] {
           return entered.load(std::memory_order_acquire) >= round * WAITERS;
         },
         setup_deadline)) {
      fail("not all waiters reached commit_wait");
    }

    // Give waiters time to enter atomic::wait rather than merely reaching the
    // call site.  A correct implementation is still correct if some waiters are
    // not yet asleep; this delay only improves the odds of hitting the race.
    std::this_thread::sleep_for(std::chrono::milliseconds(1));

    churn_round.store(round, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::microseconds(100));

    notify_round.store(round, std::memory_order_release);

    // Keep the state changing briefly while notifiers are inside notify_one.
    std::this_thread::sleep_for(std::chrono::microseconds(300));
    churn_stop.store(round, std::memory_order_release);

    const auto done_deadline = std::chrono::steady_clock::now() + DONE_TIMEOUT;

    if(!wait_until(
         [&] {
           return churn_done.load(std::memory_order_acquire) >= round * CHURNERS;
         },
         done_deadline)) {
      fail("churners did not stop");
    }

    if(!wait_until(
         [&] {
           return notify_done.load(std::memory_order_acquire) >= round * WAITERS;
         },
         done_deadline)) {
      fail("notify_one did not complete");
    }

    if(!wait_until(
         [&] {
           return done.load(std::memory_order_acquire) >= round * WAITERS;
         },
         done_deadline)) {
      fail("one or more waiters remained blocked after matching notify_one calls");
    }

    if(!wait_until(
         [&] {
           return notifier.num_waiters() == 0;
         },
         done_deadline)) {
      fail("waiter count was not cleared after all waiters returned");
    }

    completed_rounds = round;

    if(std::chrono::steady_clock::now() - test_start >= MAX_RUNTIME) {
      break;
    }
  }

  shutdown.store(true, std::memory_order_release);

  command.store(ROUNDS + 1, std::memory_order_release);
  notify_round.store(ROUNDS + 1, std::memory_order_release);
  churn_round.store(ROUNDS + 1, std::memory_order_release);
  churn_stop.store(ROUNDS + 1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  (void)completed_rounds;
  return 0;
}

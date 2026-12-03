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

#include <cstdint>

using clock_type = std::chrono::steady_clock;

template <typename Pred>
bool wait_until_for(Pred&& pred, std::chrono::milliseconds limit) {
  const auto begin = clock_type::now();
  unsigned spins = 0;
  while(!pred()) {
    if(clock_type::now() - begin > limit) {
      return false;
    }
    if((++spins & 0xff) == 0) {
      std::this_thread::yield();
    }
  }
  return true;
}

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  size_t waiters = static_cast<size_t>(hc) * 4;
  if(waiters < 16) {
    waiters = 16;
  }
  if(waiters > 96) {
    waiters = 96;
  }

  const size_t notifiers = waiters;
  const int max_rounds = 200000;
  const auto whole_test_begin = clock_type::now();
  const auto whole_test_limit = std::chrono::seconds(22);

  tf::AtomicNotifier notifier(waiters);

  std::atomic<bool> predicate {false};
  std::atomic<bool> stop {false};

  std::atomic<int> start_round {0};
  std::atomic<int> notify_round {0};

  std::atomic<size_t> checked {0};
  std::atomic<size_t> done {0};
  std::atomic<size_t> notify_done {0};

  std::vector<std::thread> threads;
  threads.reserve(waiters + notifiers);

  for(size_t i=0; i<waiters; ++i) {
    threads.emplace_back([&, i] {
      int seen = 0;
      while(true) {
        int r = start_round.load(std::memory_order_acquire);
        while(r == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
          r = start_round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        seen = r;

        notifier.prepare_wait(i);

        if(predicate.load(std::memory_order_acquire)) {
          notifier.cancel_wait(i);
          fail("predicate became true before waiter committed");
        }

        checked.fetch_add(1, std::memory_order_acq_rel);

        notifier.commit_wait(i);

        if(!predicate.load(std::memory_order_acquire)) {
          fail("waiter returned while predicate was still false");
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  for(size_t i=0; i<notifiers; ++i) {
    threads.emplace_back([&] {
      int seen = 0;
      while(true) {
        int r = notify_round.load(std::memory_order_acquire);
        while(r == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
          r = notify_round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        seen = r;
        notifier.notify_one();
        notify_done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  for(int round=1; round<=max_rounds; ++round) {
    if(clock_type::now() - whole_test_begin > whole_test_limit) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    predicate.store(false, std::memory_order_release);
    checked.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);
    notify_done.store(0, std::memory_order_release);

    start_round.store(round, std::memory_order_release);

    if(!wait_until_for([&] {
      return checked.load(std::memory_order_acquire) == waiters;
    }, std::chrono::milliseconds(2000))) {
      fail("waiters did not reach the prepared wait point");
    }

    std::this_thread::sleep_for(std::chrono::microseconds(50));

    predicate.store(true, std::memory_order_release);
    notify_round.store(round, std::memory_order_release);

    if(!wait_until_for([&] {
      return notify_done.load(std::memory_order_acquire) == notifiers;
    }, std::chrono::milliseconds(2000))) {
      fail("notify_one calls did not complete");
    }

    if(!wait_until_for([&] {
      return done.load(std::memory_order_acquire) == waiters;
    }, std::chrono::milliseconds(1000))) {
      if(notifier.num_waiters() != 0) {
        fail("lost wakeup: notify_one calls completed but waiters remained blocked");
      }
      fail("waiters did not finish after notifications");
    }

    if(notifier.num_waiters() != 0) {
      fail("round completed with a nonzero waiter count");
    }
  }

  stop.store(true, std::memory_order_release);
  start_round.fetch_add(1, std::memory_order_acq_rel);
  notify_round.fetch_add(1, std::memory_order_acq_rel);

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("test ended with a nonzero waiter count");
  }

  return 0;
}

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

#include <csignal>
#include <cstdint>
#include <pthread.h>

using clock_type = std::chrono::steady_clock;

static volatile std::sig_atomic_t signal_armed = 0;

extern "C" void slow_signal_handler(int) {
  if(signal_armed) {
    for(volatile unsigned k=0; k<50000; ++k) {
    }
  }
}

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
  struct sigaction sa;
  sa.sa_handler = slow_signal_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  if(sigaction(SIGUSR1, &sa, nullptr) != 0) {
    fail("sigaction failed");
  }

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  size_t waiters = static_cast<size_t>(hc) * 2;
  if(waiters < 16) {
    waiters = 16;
  }
  if(waiters > 64) {
    waiters = 64;
  }

  tf::AtomicNotifier notifier(waiters);

  std::atomic<bool> predicate {false};
  std::atomic<bool> stop {false};

  std::atomic<int> start_round {0};
  std::atomic<size_t> checked {0};
  std::atomic<size_t> done {0};

  std::vector<std::thread> threads;
  threads.reserve(waiters);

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

  pthread_t main_thread = pthread_self();
  std::atomic<bool> signal_stop {false};

  std::vector<std::thread> signalers;
  for(unsigned i=0; i<2; ++i) {
    signalers.emplace_back([&] {
      while(!signal_stop.load(std::memory_order_acquire)) {
        if(signal_armed) {
          pthread_kill(main_thread, SIGUSR1);
        }
        else {
          std::this_thread::yield();
        }
      }
    });
  }

  const int max_rounds = 200000;
  const auto whole_begin = clock_type::now();
  const auto whole_limit = std::chrono::seconds(23);

  for(int round=1; round<=max_rounds; ++round) {
    if(clock_type::now() - whole_begin > whole_limit) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    predicate.store(false, std::memory_order_release);
    checked.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    start_round.store(round, std::memory_order_release);

    if(!wait_until_for([&] {
      return checked.load(std::memory_order_acquire) == waiters;
    }, std::chrono::milliseconds(2000))) {
      fail("waiters did not reach the prepared wait point");
    }

    std::this_thread::sleep_for(std::chrono::microseconds(200));

    predicate.store(true, std::memory_order_release);

    signal_armed = 1;

    while(done.load(std::memory_order_acquire) < waiters) {
      const size_t before = done.load(std::memory_order_acquire);

      notifier.notify_one();

      if(!wait_until_for([&] {
        return done.load(std::memory_order_acquire) > before ||
               done.load(std::memory_order_acquire) == waiters;
      }, std::chrono::milliseconds(200))) {
        signal_armed = 0;

        if(notifier.num_waiters() != 0) {
          fail("lost wakeup: notify_one returned but no waiter made progress");
        }

        fail("notify_one returned but waiter completion was not observed");
      }
    }

    signal_armed = 0;

    if(!wait_until_for([&] {
      return done.load(std::memory_order_acquire) == waiters;
    }, std::chrono::milliseconds(1000))) {
      if(notifier.num_waiters() != 0) {
        fail("round ended with blocked waiters");
      }
      fail("round ended before all waiters reported completion");
    }

    if(notifier.num_waiters() != 0) {
      fail("round completed with a nonzero waiter count");
    }
  }

  signal_armed = 0;
  signal_stop.store(true, std::memory_order_release);

  for(auto& t : signalers) {
    t.join();
  }

  stop.store(true, std::memory_order_release);
  predicate.store(true, std::memory_order_release);
  start_round.fetch_add(1, std::memory_order_acq_rel);
  notifier.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("test ended with a nonzero waiter count");
  }

  return 0;
}

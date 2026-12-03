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

#include <algorithm>
#include <csignal>
#include <climits>
#include <memory>
#include <pthread.h>

namespace {

volatile std::sig_atomic_t signal_sink = 0;

extern "C" void sigusr1_handler(int) {
  // Keep this async-signal-safe: no library calls, just a short busy delay.
  // The delay is long enough to amplify an unlucky interruption inside
  // notify_one, but short enough to avoid starving a correct implementation.
  for(int i = 0; i < 50000; ++i) {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" ::: "memory");
#endif
    signal_sink += 1;
  }
}

inline void cpu_relax() {
#if defined(__GNUC__) || defined(__clang__)
  #if defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
  #else
    asm volatile("" ::: "memory");
  #endif
#else
  std::this_thread::yield();
#endif
}

template <typename Pred>
bool wait_for_pred(Pred&& pred, std::chrono::milliseconds limit) {
  const auto deadline = std::chrono::steady_clock::now() + limit;
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    for(int i = 0; i < 200; ++i) {
      cpu_relax();
    }
    std::this_thread::yield();
  }
  return true;
}

}  // namespace

int main() {
  struct sigaction sa;
  sa.sa_handler = sigusr1_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  if(sigaction(SIGUSR1, &sa, nullptr) != 0) {
    fail("sigaction(SIGUSR1) failed");
  }

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) {
    hw = 4;
  }

  // Enough independent races to get many chances per round, but not so many
  // that a correct implementation is likely to trip the timeout on a small VM.
  const int pairs = static_cast<int>(std::clamp<unsigned>(hw * 2, 8, 32));

  std::vector<std::unique_ptr<tf::AtomicNotifier>> notifiers;
  notifiers.reserve(pairs);
  for(int i = 0; i < pairs; ++i) {
    notifiers.emplace_back(std::make_unique<tf::AtomicNotifier>(1));
  }

  std::unique_ptr<std::atomic<bool>[]> predicate(new std::atomic<bool>[pairs]);
  for(int i = 0; i < pairs; ++i) {
    predicate[i].store(false, std::memory_order_relaxed);
  }

  std::atomic<int> start_round {0};
  std::atomic<int> race_round {0};
  std::atomic<int> checked_count {0};
  std::atomic<int> done_count {0};
  std::atomic<bool> stop_workers {false};
  std::atomic<bool> signal_active {false};
  std::atomic<bool> stop_signaler {false};

  std::vector<std::thread> waiters;
  std::vector<std::thread> notify_threads;
  std::vector<pthread_t> notify_native;
  waiters.reserve(pairs);
  notify_threads.reserve(pairs);
  notify_native.reserve(pairs);

  for(int i = 0; i < pairs; ++i) {
    waiters.emplace_back([&, i] {
      for(int r = 1;; ++r) {
        while(!stop_workers.load(std::memory_order_acquire) &&
              start_round.load(std::memory_order_acquire) < r) {
          cpu_relax();
        }

        if(stop_workers.load(std::memory_order_acquire)) {
          return;
        }

        tf::AtomicNotifier& n = *notifiers[i];

        n.prepare_wait(0);

        if(predicate[i].load(std::memory_order_acquire)) {
          n.cancel_wait(0);
          done_count.fetch_add(1, std::memory_order_acq_rel);
          continue;
        }

        checked_count.fetch_add(1, std::memory_order_acq_rel);

        while(!stop_workers.load(std::memory_order_acquire) &&
              race_round.load(std::memory_order_acquire) < r) {
          cpu_relax();
        }

        if(stop_workers.load(std::memory_order_acquire)) {
          n.cancel_wait(0);
          return;
        }

        n.commit_wait(0);

        if(!predicate[i].load(std::memory_order_acquire)) {
          fail("waiter returned before its predicate was set");
        }

        done_count.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  for(int i = 0; i < pairs; ++i) {
    notify_threads.emplace_back([&, i] {
      for(int r = 1;; ++r) {
        while(!stop_workers.load(std::memory_order_acquire) &&
              start_round.load(std::memory_order_acquire) < r) {
          cpu_relax();
        }

        if(stop_workers.load(std::memory_order_acquire)) {
          return;
        }

        while(!stop_workers.load(std::memory_order_acquire) &&
              race_round.load(std::memory_order_acquire) < r) {
          cpu_relax();
        }

        if(stop_workers.load(std::memory_order_acquire)) {
          return;
        }

        predicate[i].store(true, std::memory_order_release);
        notifiers[i]->notify_one();
      }
    });
    notify_native.push_back(notify_threads.back().native_handle());
  }

  std::thread signaler([&] {
    while(!stop_signaler.load(std::memory_order_acquire)) {
      if(signal_active.load(std::memory_order_acquire)) {
        for(pthread_t t : notify_native) {
          pthread_kill(t, SIGUSR1);
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
      else {
        std::this_thread::yield();
      }
    }
  });

  const auto test_begin = std::chrono::steady_clock::now();
  const auto time_budget = std::chrono::seconds(18);
  const int max_rounds = 1000000;

  int r = 1;
  for(; r <= max_rounds; ++r) {
    if(std::chrono::steady_clock::now() - test_begin >= time_budget) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    signal_active.store(false, std::memory_order_release);
    checked_count.store(0, std::memory_order_release);
    done_count.store(0, std::memory_order_release);

    for(int i = 0; i < pairs; ++i) {
      predicate[i].store(false, std::memory_order_release);
    }

    start_round.store(r, std::memory_order_release);

    if(!wait_for_pred([&] {
         return checked_count.load(std::memory_order_acquire) == pairs;
       }, std::chrono::seconds(5))) {
      fail("waiters did not all reach the prepared/checked race point");
    }

    signal_active.store(true, std::memory_order_release);
    race_round.store(r, std::memory_order_release);

    if(!wait_for_pred([&] {
         return done_count.load(std::memory_order_acquire) == pairs;
       }, std::chrono::seconds(3))) {
      signal_active.store(false, std::memory_order_release);
      fail("lost wakeup: a waiter did not return after notify_one");
    }

    signal_active.store(false, std::memory_order_release);

    for(int i = 0; i < pairs; ++i) {
      if(notifiers[i]->num_waiters() != 0) {
        fail("notifier waiter count was nonzero after all waiters returned");
      }
    }
  }

  signal_active.store(false, std::memory_order_release);
  stop_signaler.store(true, std::memory_order_release);
  signaler.join();

  stop_workers.store(true, std::memory_order_release);
  start_round.store(INT_MAX, std::memory_order_release);
  race_round.store(INT_MAX, std::memory_order_release);

  for(auto& t : waiters) {
    t.join();
  }
  for(auto& t : notify_threads) {
    t.join();
  }

  return 0;
}

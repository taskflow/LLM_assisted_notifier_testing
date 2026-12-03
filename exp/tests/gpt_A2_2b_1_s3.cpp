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

using clock_type = std::chrono::steady_clock;

template <typename Pred>
static bool wait_until_deadline(Pred&& pred, clock_type::time_point deadline) {
  int spins = 0;
  while(!pred()) {
    if(clock_type::now() >= deadline) {
      return false;
    }

    if(++spins < 1000) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  return true;
}

int main() {
  const auto global_start = clock_type::now();
  const auto global_deadline = global_start + std::chrono::seconds(22);

  unsigned hc = std::thread::hardware_concurrency();
  std::size_t N = hc ? static_cast<std::size_t>(hc) * 2u : 8u;
  if(N < 8u) {
    N = 8u;
  }
  if(N > 32u) {
    N = 32u;
  }

  const int max_rounds = 20000;

  for(int round = 0; round < max_rounds; ++round) {
    if(clock_type::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::AtomicNotifier notifier(N);

    std::atomic<int> prepared {0};
    std::atomic<int> committing {0};
    std::atomic<int> woke {0};
    std::atomic<int> gate {0};

    std::vector<std::thread> threads;
    threads.reserve(N);

    for(std::size_t i = 0; i < N; ++i) {
      threads.emplace_back([&, i] {
        notifier.prepare_wait(i);

        prepared.fetch_add(1, std::memory_order_release);

        while(gate.load(std::memory_order_acquire) == 0) {
          gate.wait(0, std::memory_order_relaxed);
        }

        committing.fetch_add(1, std::memory_order_release);

        notifier.commit_wait(i);

        woke.fetch_add(1, std::memory_order_acq_rel);
      });
    }

    auto round_deadline = clock_type::now() + std::chrono::seconds(2);
    if(round_deadline > global_start + std::chrono::seconds(24)) {
      round_deadline = global_start + std::chrono::seconds(24);
    }

    if(!wait_until_deadline([&] {
         return prepared.load(std::memory_order_acquire) == static_cast<int>(N) &&
                notifier.num_waiters() == N;
       }, round_deadline)) {
      fail("not all threads reached prepared waiter state");
    }

    gate.store(1, std::memory_order_release);
    gate.notify_all();

    if(!wait_until_deadline([&] {
         return committing.load(std::memory_order_acquire) == static_cast<int>(N);
       }, round_deadline)) {
      fail("not all threads entered committed waiter state");
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(2));

    if(woke.load(std::memory_order_acquire) != 0) {
      fail("waiter woke before notification");
    }

    notifier.notify_all();

    if(!wait_until_deadline([&] {
         int n = woke.load(std::memory_order_acquire);
         if(n > static_cast<int>(N)) {
           fail("too many waiters woke");
         }
         return n == static_cast<int>(N);
       }, round_deadline)) {
      fail("timeout waiting for all committed waiters to wake");
    }

    for(auto& t : threads) {
      t.join();
    }

    if(woke.load(std::memory_order_acquire) != static_cast<int>(N)) {
      fail("wrong number of waiters woke");
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier still reports waiters after all threads joined");
    }
  }

  return 0;
}

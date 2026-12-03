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

template <typename Pred>
bool spin_until(Pred&& pred, Clock::time_point deadline) {
  unsigned spins = 0;
  while(Clock::now() < deadline) {
    if(pred()) {
      return true;
    }
    if((++spins & 1023u) == 0u) {
      std::this_thread::yield();
    }
  }
  return pred();
}

static void run_round(int round, std::size_t N) {

  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  tf::NonblockingNotifier notifier(N);

  std::atomic<bool> go {false};
  std::atomic<bool> predicate {false};
  std::atomic<int> started {0};
  std::atomic<int> woke {0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(std::size_t i=0; i<N; ++i) {
    threads.emplace_back([&, i] {
      started.fetch_add(1, std::memory_order_seq_cst);

      while(!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      notifier.prepare_wait(i);

      if(predicate.load(std::memory_order_seq_cst)) {
        notifier.cancel_wait(i);
      }
      else {
        notifier.commit_wait(i);
      }

      woke.fetch_add(1, std::memory_order_seq_cst);
    });
  }

  if(!spin_until([&] {
    return started.load(std::memory_order_seq_cst) == static_cast<int>(N);
  }, Clock::now() + std::chrono::seconds(2))) {
    fail("timeout waiting for worker threads to start");
  }

  go.store(true, std::memory_order_release);

  if(!spin_until([&] {
    if(woke.load(std::memory_order_seq_cst) != 0) {
      fail("a thread woke before any notification");
    }
    return notifier.num_waiters() == N;
  }, Clock::now() + std::chrono::seconds(2))) {
    fail("timeout waiting for all threads to enter committed waiter state");
  }

  if(woke.load(std::memory_order_seq_cst) != 0) {
    fail("a thread woke before notification after all waiters committed");
  }

  const int mode = round % 3;
  std::size_t expected_first = N;

  predicate.store(true, std::memory_order_seq_cst);

  if(mode == 0) {
    expected_first = N;
    notifier.notify_all();
  }
  else if(mode == 1) {
    expected_first = N / 2;
    if(expected_first == 0) {
      expected_first = 1;
    }
    notifier.notify_n(expected_first);
  }
  else {
    expected_first = 1;
    notifier.notify_one();
  }

  if(!spin_until([&] {
    return woke.load(std::memory_order_seq_cst) >= static_cast<int>(expected_first);
  }, Clock::now() + std::chrono::seconds(2))) {
    fail("timeout waiting for expected notified threads to wake");
  }

  if(woke.load(std::memory_order_seq_cst) != static_cast<int>(expected_first)) {
    fail("wrong number of threads woke after first notification");
  }

  if(expected_first < N) {
    const auto quiet_until = Clock::now() + std::chrono::milliseconds(2);
    while(Clock::now() < quiet_until) {
      if(woke.load(std::memory_order_seq_cst) != static_cast<int>(expected_first)) {
        fail("too many threads woke after partial notification");
      }
      std::this_thread::yield();
    }

    notifier.notify_all();

    if(!spin_until([&] {
      return woke.load(std::memory_order_seq_cst) >= static_cast<int>(N);
    }, Clock::now() + std::chrono::seconds(2))) {
      fail("timeout waking remaining waiters during cleanup notification");
    }
  }

  if(woke.load(std::memory_order_seq_cst) != static_cast<int>(N)) {
    fail("wrong total number of threads woke in round");
  }

  for(auto& t : threads) {
    t.join();
  }

  if(woke.load(std::memory_order_seq_cst) != static_cast<int>(N)) {
    fail("wrong total number of threads woke after join");
  }
}

int main() {

  unsigned hc = std::thread::hardware_concurrency();

  std::size_t N = hc ? static_cast<std::size_t>(hc) * 2u : 16u;
  if(N < 8u) {
    N = 8u;
  }
  if(N > 64u) {
    N = 64u;
  }

  const auto stop = Clock::now() + std::chrono::seconds(23);
  const int max_rounds = 1000;

  for(int round=0; round<max_rounds; ++round) {
    if(Clock::now() + std::chrono::seconds(5) >= stop) {
      break;
    }
    run_round(round, N);
  }

  return 0;
}

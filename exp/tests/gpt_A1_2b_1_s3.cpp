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

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  size_t N = hc ? static_cast<size_t>(hc) : 8u;
  if(N < 4) {
    N = 4;
  }
  if(N > 16) {
    N = 16;
  }

  constexpr int MAX_ROUNDS = 10000;

  tf::AtomicNotifier notifier(N);

  std::vector<std::atomic<int>> state(N);
  for(size_t i=0; i<N; ++i) {
    state[i].store(0, std::memory_order_relaxed);
  }

  std::atomic<int> start_round {0};
  std::atomic<int> commit_round {0};
  std::atomic<int> woke_count {0};
  std::atomic<int> done_count {0};
  std::atomic<bool> stop {false};

  auto all_state_at_least = [&](int v) {
    for(size_t i=0; i<N; ++i) {
      if(state[i].load(std::memory_order_acquire) < v) {
        return false;
      }
    }
    return true;
  };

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

        notifier.prepare_wait(i);
        state[i].store(1, std::memory_order_release);

        int cr = commit_round.load(std::memory_order_acquire);
        while(cr < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          commit_round.wait(cr, std::memory_order_relaxed);
          cr = commit_round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        state[i].store(2, std::memory_order_release);
        notifier.commit_wait(i);

        int w = woke_count.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(w > static_cast<int>(N)) {
          fail("more threads woke than expected");
        }

        state[i].store(3, std::memory_order_release);
        done_count.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto overall_deadline = Clock::now() + std::chrono::seconds(22);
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

    woke_count.store(0, std::memory_order_release);
    done_count.store(0, std::memory_order_release);

    for(size_t i=0; i<N; ++i) {
      state[i].store(0, std::memory_order_release);
    }

    start_round.store(r, std::memory_order_release);
    start_round.notify_all();

    auto deadline = Clock::now() + std::chrono::seconds(2);

    if(!wait_until([&] {
      return all_state_at_least(1) && notifier.num_waiters() == N;
    }, deadline)) {
      fail("not all threads reached prepared waiter state");
    }

    if(woke_count.load(std::memory_order_acquire) != 0) {
      fail("thread woke before commit gate opened");
    }

    commit_round.store(r, std::memory_order_release);
    commit_round.notify_all();

    deadline = Clock::now() + std::chrono::seconds(2);

    if(!wait_until([&] {
      return all_state_at_least(2) && notifier.num_waiters() == N;
    }, deadline)) {
      fail("not all threads reached committed waiter state");
    }

    auto settle_until = Clock::now() + std::chrono::microseconds(500);
    while(Clock::now() < settle_until) {
      if(woke_count.load(std::memory_order_acquire) != 0) {
        fail("thread woke before notification");
      }
      if(notifier.num_waiters() != N) {
        fail("waiter count changed before notification");
      }
      std::this_thread::yield();
    }

    if(notifier.num_waiters() != N) {
      fail("notifier lost waiter before notification");
    }

    if((r % 3) == 0) {
      notifier.notify_all();
    }
    else if((r % 3) == 1) {
      for(size_t k=0; k<N; ++k) {
        notifier.notify_one();
      }
    }
    else {
      notifier.notify_n(N);
    }

    deadline = Clock::now() + std::chrono::seconds(2);

    if(!wait_until([&] {
      int w = woke_count.load(std::memory_order_acquire);
      if(w > static_cast<int>(N)) {
        fail("more threads woke than expected");
      }
      return w == static_cast<int>(N) &&
             done_count.load(std::memory_order_acquire) == static_cast<int>(N);
    }, deadline)) {
      if(woke_count.load(std::memory_order_acquire) < static_cast<int>(N)) {
        fail("lost wakeup: fewer threads woke than expected");
      }
      fail("wakeup accounting mismatch");
    }

    if(woke_count.load(std::memory_order_acquire) != static_cast<int>(N)) {
      fail("wrong number of threads woke");
    }

    if(done_count.load(std::memory_order_acquire) != static_cast<int>(N)) {
      fail("not all woken threads completed");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter count nonzero after wakeup");
    }

    completed_rounds = r;
  }

  stop.store(true, std::memory_order_release);

  start_round.store(completed_rounds + 1, std::memory_order_release);
  start_round.notify_all();

  commit_round.store(completed_rounds + 1, std::memory_order_release);
  commit_round.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("waiter count nonzero at shutdown");
  }

  return 0;
}

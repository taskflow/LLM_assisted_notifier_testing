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

int main() {
  using clock = std::chrono::steady_clock;

  const unsigned hc = std::thread::hardware_concurrency();
  const int N = hc == 0 ? 16 : (hc < 8 ? 16 : (hc > 32 ? 32 : static_cast<int>(hc)));
  const int MAX_ROUNDS = 2000;

  tf::AtomicNotifier notifier(static_cast<size_t>(N));

  std::atomic<int> round_start{0};
  std::atomic<int> commit_round{0};
  std::atomic<int> ready{0};
  std::atomic<int> entered_commit{0};
  std::atomic<int> woke{0};
  std::atomic<bool> stop{false};

  auto wait_until = [](auto&& pred, clock::time_point deadline) -> bool {
    while(!pred()) {
      if(clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
  };

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(N));

  for(int i=0; i<N; ++i) {
    threads.emplace_back([&, i] {
      int last_round = 0;

      for(;;) {
        int r = round_start.load(std::memory_order_acquire);
        while(r == last_round && !stop.load(std::memory_order_acquire)) {
          round_start.wait(r, std::memory_order_acquire);
          r = round_start.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        if(r != last_round + 1) {
          fail("round number skipped");
        }

        last_round = r;

        notifier.prepare_wait(static_cast<size_t>(i));

        const int nr = ready.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(nr > N) {
          fail("too many threads prepared");
        }

        int gate = commit_round.load(std::memory_order_acquire);
        while(gate < r && !stop.load(std::memory_order_acquire)) {
          commit_round.wait(gate, std::memory_order_acquire);
          gate = commit_round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        if(gate != r) {
          fail("commit gate round mismatch");
        }

        const int ne = entered_commit.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(ne > N) {
          fail("too many threads entered commit_wait");
        }

        notifier.commit_wait(static_cast<size_t>(i));

        const int nw = woke.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(nw > N) {
          fail("more threads woke than expected");
        }
      }
    });
  }

  const auto test_deadline = clock::now() + std::chrono::seconds(20);

  for(int round=1; round<=MAX_ROUNDS; ++round) {
    if(clock::now() >= test_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    ready.store(0, std::memory_order_release);
    entered_commit.store(0, std::memory_order_release);
    woke.store(0, std::memory_order_release);

    round_start.store(round, std::memory_order_release);
    round_start.notify_all();

    const auto phase_deadline = clock::now() + std::chrono::seconds(3);

    if(!wait_until([&] {
      return ready.load(std::memory_order_acquire) == N;
    }, phase_deadline)) {
      fail("timeout waiting for all threads to prepare_wait");
    }

    if(ready.load(std::memory_order_acquire) != N) {
      fail("wrong number of prepared waiters");
    }

    if(notifier.num_waiters() != static_cast<size_t>(N)) {
      fail("notifier waiter count is wrong after prepare_wait");
    }

    commit_round.store(round, std::memory_order_release);
    commit_round.notify_all();

    if(!wait_until([&] {
      return entered_commit.load(std::memory_order_acquire) == N;
    }, phase_deadline)) {
      fail("timeout waiting for all threads to enter committed waiter state");
    }

    if(entered_commit.load(std::memory_order_acquire) != N) {
      fail("wrong number of committed waiters");
    }

    if(woke.load(std::memory_order_acquire) != 0) {
      fail("a waiter woke before notify_all");
    }

    const auto settle_until = clock::now() + std::chrono::milliseconds(1);
    while(clock::now() < settle_until) {
      if(woke.load(std::memory_order_acquire) != 0) {
        fail("a waiter woke during pre-notify settling");
      }
      if(notifier.num_waiters() != static_cast<size_t>(N)) {
        fail("notifier waiter count changed before notify_all");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    notifier.notify_all();

    if(!wait_until([&] {
      const int nw = woke.load(std::memory_order_acquire);
      if(nw > N) {
        fail("more waiters woke than were notified");
      }
      return nw == N;
    }, phase_deadline)) {
      fail("lost wakeup/deadlock: not all committed waiters woke");
    }

    if(woke.load(std::memory_order_acquire) != N) {
      fail("wrong number of waiters woke");
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier still reports waiters after all woke");
    }
  }

  stop.store(true, std::memory_order_release);
  round_start.notify_all();
  commit_round.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

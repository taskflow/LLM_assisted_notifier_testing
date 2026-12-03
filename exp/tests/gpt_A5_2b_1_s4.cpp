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

template <typename P>
bool wait_until_for(P&& pred, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

int main() {
  constexpr size_t N = 32;
  constexpr int MAX_ROUNDS = 10000;

  const auto global_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(18);

  tf::AtomicNotifier notifier(N);

  std::atomic<int> current_round{-1};
  std::atomic<bool> stop{false};
  std::atomic<bool> commit_gate{false};

  std::atomic<size_t> prepared{0};
  std::atomic<size_t> entered_commit{0};
  std::atomic<size_t> woken{0};
  std::atomic<size_t> done{0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t i=0; i<N; ++i) {
    threads.emplace_back([&, i] {
      for(int r=0;; ++r) {
        while(current_round.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        notifier.prepare_wait(i);
        prepared.fetch_add(1, std::memory_order_acq_rel);

        while(!commit_gate.load(std::memory_order_acquire)) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        // From this point on, the worker is committed to blocking in the
        // notifier unless a notification changes the epoch.
        entered_commit.fetch_add(1, std::memory_order_acq_rel);
        notifier.commit_wait(i);

        const auto nw = woken.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(nw > N) {
          fail("more threads woke than expected");
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  int round = 0;

  for(; round<MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_release);
    entered_commit.store(0, std::memory_order_release);
    woken.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);
    commit_gate.store(false, std::memory_order_release);

    current_round.store(round, std::memory_order_release);

    if(!wait_until_for([&] {
      return prepared.load(std::memory_order_acquire) == N &&
             notifier.num_waiters() == N;
    }, std::chrono::seconds(3))) {
      fail("not all threads reached prepared waiter state");
    }

    if(woken.load(std::memory_order_acquire) != 0) {
      fail("thread woke before notification");
    }

    commit_gate.store(true, std::memory_order_release);

    if(!wait_until_for([&] {
      return entered_commit.load(std::memory_order_acquire) == N;
    }, std::chrono::seconds(3))) {
      fail("not all threads entered committed waiter state");
    }

    // Give every worker that has crossed the committed-to-wait point a chance
    // to actually park in commit_wait before any notification is issued.
    const auto settle_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(1);
    while(std::chrono::steady_clock::now() < settle_until) {
      if(woken.load(std::memory_order_acquire) != 0) {
        fail("thread woke before notification");
      }
      if(notifier.num_waiters() != N) {
        fail("waiter count changed before notification");
      }
      std::this_thread::yield();
    }

    if(woken.load(std::memory_order_acquire) != 0) {
      fail("thread woke before notification");
    }

    if(notifier.num_waiters() != N) {
      fail("not all waiters remained committed before notification");
    }

    // Exercise both the broadcast path and the repeated single-wake path.
    // In either case, exactly N committed waiters are expected to return.
    if((round & 1) == 0) {
      notifier.notify_all();
    }
    else {
      for(size_t k=0; k<N; ++k) {
        notifier.notify_one();
      }
    }

    if(!wait_until_for([&] {
      return woken.load(std::memory_order_acquire) >= N;
    }, std::chrono::seconds(3))) {
      fail("lost wakeup: committed waiters did not all wake");
    }

    const auto observed = woken.load(std::memory_order_acquire);
    if(observed != N) {
      fail("wrong number of threads woke");
    }

    if(!wait_until_for([&] {
      return done.load(std::memory_order_acquire) == N;
    }, std::chrono::seconds(3))) {
      fail("woken threads did not finish the round");
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier waiter count did not return to zero");
    }
  }

  stop.store(true, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

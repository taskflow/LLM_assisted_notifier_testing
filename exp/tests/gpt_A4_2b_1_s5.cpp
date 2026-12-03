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

  constexpr int N = 16;
  constexpr int ROUNDS = 2000;

  tf::AtomicNotifier notifier(static_cast<size_t>(N));

  std::atomic<int> current_round{0};
  std::atomic<int> commit_round{0};

  std::atomic<int> prepared{0};
  std::atomic<int> entered_commit{0};
  std::atomic<int> woke{0};
  std::atomic<int> done{0};

  auto wait_exact = [](std::atomic<int>& counter, int target, const char* why) {
    const auto deadline = clock::now() + std::chrono::seconds(2);

    for(;;) {
      const int v = counter.load(std::memory_order_seq_cst);

      if(v == target) {
        return;
      }

      if(v > target) {
        fail("counter exceeded expected value");
      }

      if(clock::now() >= deadline) {
        fail(why);
      }

      std::this_thread::yield();
    }
  };

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(int id=0; id<N; ++id) {
    threads.emplace_back([&, id] {
      for(int r=1; r<=ROUNDS; ++r) {
        for(;;) {
          const int cr = current_round.load(std::memory_order_seq_cst);
          if(cr == r) {
            break;
          }
          if(cr > r) {
            fail("worker observed skipped round");
          }
          std::this_thread::yield();
        }

        notifier.prepare_wait(static_cast<size_t>(id));

        {
          const int v = prepared.fetch_add(1, std::memory_order_seq_cst) + 1;
          if(v > N) {
            fail("too many prepared waiters");
          }
        }

        for(;;) {
          const int gr = commit_round.load(std::memory_order_seq_cst);
          if(gr == r) {
            break;
          }
          if(gr > r) {
            fail("worker observed skipped commit round");
          }
          std::this_thread::yield();
        }

        {
          const int v = entered_commit.fetch_add(1, std::memory_order_seq_cst) + 1;
          if(v > N) {
            fail("too many committed waiters");
          }
        }

        notifier.commit_wait(static_cast<size_t>(id));
        notifier.cancel_wait(static_cast<size_t>(id));

        {
          const int v = woke.fetch_add(1, std::memory_order_seq_cst) + 1;
          if(v > N) {
            fail("more threads woke than expected");
          }
        }

        {
          const int v = done.fetch_add(1, std::memory_order_seq_cst) + 1;
          if(v > N) {
            fail("more threads finished than expected");
          }
        }
      }
    });
  }

  for(int r=1; r<=ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    if(notifier.num_waiters() != 0) {
      fail("waiter count nonzero at start of round");
    }

    prepared.store(0, std::memory_order_seq_cst);
    entered_commit.store(0, std::memory_order_seq_cst);
    woke.store(0, std::memory_order_seq_cst);
    done.store(0, std::memory_order_seq_cst);

    current_round.store(r, std::memory_order_seq_cst);

    wait_exact(prepared, N, "timeout waiting for all threads to prepare_wait");

    if(notifier.num_waiters() != static_cast<size_t>(N)) {
      fail("notifier does not report the expected prepared waiter count");
    }

    commit_round.store(r, std::memory_order_seq_cst);

    wait_exact(entered_commit, N, "timeout waiting for all threads to enter commit_wait");

    const auto park_until = clock::now() + std::chrono::milliseconds(1);
    while(clock::now() < park_until) {
      if(woke.load(std::memory_order_seq_cst) != 0) {
        fail("thread woke before notification");
      }

      if(notifier.num_waiters() != static_cast<size_t>(N)) {
        fail("waiter count changed before notification");
      }

      std::this_thread::yield();
    }

    if(woke.load(std::memory_order_seq_cst) != 0) {
      fail("thread woke before notify_all");
    }

    notifier.notify_all();

    wait_exact(done, N, "timeout waiting for all committed waiters to wake");

    if(woke.load(std::memory_order_seq_cst) != N) {
      fail("wrong number of threads woke after notify_all");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter count nonzero after all waiters woke and canceled");
    }
  }

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("waiter count nonzero at end of test");
  }

  return 0;
}

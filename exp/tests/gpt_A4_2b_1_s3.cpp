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

  unsigned hc = std::thread::hardware_concurrency();
  int N = hc ? static_cast<int>(hc) : 8;
  if(N < 8) {
    N = 8;
  }
  if(N > 32) {
    N = 32;
  }

  constexpr int MAX_ROUNDS = 2000;

  tf::AtomicNotifier notifier(static_cast<size_t>(N));

  std::atomic<int> announced_round{-1};
  std::atomic<int> commit_round{-1};

  std::atomic<int> prepared{0};
  std::atomic<int> entered_commit{0};
  std::atomic<int> woke{0};
  std::atomic<int> cleaned{0};

  std::atomic<bool> stop{false};

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(N));

  for(int i=0; i<N; ++i) {
    threads.emplace_back([&, i] {
      int seen_round = -1;

      for(;;) {
        int r = -1;

        while(true) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }

          r = announced_round.load(std::memory_order_acquire);
          if(r != seen_round) {
            break;
          }

          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        seen_round = r;

        notifier.prepare_wait(static_cast<size_t>(i));

        int p = prepared.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(p > N) {
          fail("more threads prepared than expected");
        }

        while(commit_round.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        int e = entered_commit.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(e > N) {
          fail("more threads entered commit_wait than expected");
        }

        notifier.commit_wait(static_cast<size_t>(i));

        int w = woke.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(w > N) {
          fail("more threads woke than expected");
        }

        notifier.cancel_wait(static_cast<size_t>(i));

        int c = cleaned.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(c > N) {
          fail("more threads cleaned than expected");
        }
      }
    });
  }

  const auto test_start = clock::now();
  const auto stop_starting_rounds_at = test_start + std::chrono::seconds(20);
  const auto hard_deadline = test_start + std::chrono::seconds(23);

  auto check_hard_deadline = [&](const char* why) {
    if(clock::now() >= hard_deadline) {
      fail(why);
    }
  };

  auto wait_for_at_least = [&](std::atomic<int>& counter, int expected, const char* why) {
    const auto stage_deadline = clock::now() + std::chrono::seconds(3);

    while(counter.load(std::memory_order_acquire) < expected) {
      if(clock::now() >= stage_deadline) {
        fail(why);
      }
      check_hard_deadline("hard timeout");
      std::this_thread::yield();
    }
  };

  int rounds_run = 0;

  for(int r=0; r<MAX_ROUNDS && clock::now() < stop_starting_rounds_at; ++r) {
    rounds_run = r + 1;

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_release);
    entered_commit.store(0, std::memory_order_release);
    woke.store(0, std::memory_order_release);
    cleaned.store(0, std::memory_order_release);
    commit_round.store(-1, std::memory_order_release);

    if(notifier.num_waiters() != 0) {
      fail("waiter count nonzero at start of round");
    }

    announced_round.store(r, std::memory_order_release);

    wait_for_at_least(prepared, N, "timeout waiting for all threads to prepare_wait");

    if(prepared.load(std::memory_order_acquire) != N) {
      fail("prepared count is not exactly expected");
    }

    if(notifier.num_waiters() != static_cast<size_t>(N)) {
      fail("notifier waiter count does not match prepared threads");
    }

    commit_round.store(r, std::memory_order_release);

    wait_for_at_least(entered_commit, N, "timeout waiting for all threads to enter commit_wait");

    if(entered_commit.load(std::memory_order_acquire) != N) {
      fail("entered commit_wait count is not exactly expected");
    }

    const auto settle_until = clock::now() + std::chrono::milliseconds(3);
    while(clock::now() < settle_until) {
      if(woke.load(std::memory_order_acquire) != 0) {
        fail("thread woke before notification");
      }
      check_hard_deadline("hard timeout while settling committed waiters");
      std::this_thread::yield();
    }

    notifier.notify_all();

    wait_for_at_least(woke, N, "timeout waiting for notified threads to wake");

    if(woke.load(std::memory_order_acquire) != N) {
      fail("wake count is not exactly expected");
    }

    wait_for_at_least(cleaned, N, "timeout waiting for woken threads to clean up");

    if(cleaned.load(std::memory_order_acquire) != N) {
      fail("cleanup count is not exactly expected");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter count nonzero after all waiters woke and canceled");
    }
  }

  if(rounds_run == 0) {
    fail("no rounds were run");
  }

  stop.store(true, std::memory_order_release);
  announced_round.store(MAX_ROUNDS + 1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("waiter count nonzero at end of test");
  }

  return 0;
}

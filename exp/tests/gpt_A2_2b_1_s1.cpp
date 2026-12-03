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

using namespace std::chrono_literals;

template <typename P>
bool wait_until_pred(P&& pred, std::chrono::steady_clock::time_point deadline) {
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(50us);
  }
  return true;
}

int main() {
  constexpr size_t N = 64;
  constexpr int MAX_ROUNDS = 3000;

  tf::AtomicNotifier notifier(N);

  std::atomic<int> start_round {-1};
  std::atomic<int> go_commit {-1};
  std::atomic<int> prepared {0};
  std::atomic<int> entering_commit {0};
  std::atomic<int> woke {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t tid=0; tid<N; ++tid) {
    threads.emplace_back([&, tid] {
      for(int r=0; r<MAX_ROUNDS; ++r) {

        while(true) {
          if(stop.load()) {
            return;
          }
          int s = start_round.load();
          if(s >= r) {
            break;
          }
          start_round.wait(s);
        }

        if(stop.load()) {
          return;
        }

        if(start_round.load() != r) {
          fail("round synchronization error before prepare_wait");
        }

        notifier.prepare_wait(tid);

        prepared.fetch_add(1);
        prepared.notify_all();

        while(true) {
          if(stop.load()) {
            return;
          }
          int g = go_commit.load();
          if(g >= r) {
            break;
          }
          go_commit.wait(g);
        }

        if(stop.load()) {
          return;
        }

        if(go_commit.load() != r) {
          fail("round synchronization error before commit_wait");
        }

        entering_commit.fetch_add(1);
        entering_commit.notify_all();

        notifier.commit_wait(tid);

        woke.fetch_add(1);
        woke.notify_all();
      }
    });
  }

  const auto test_begin = std::chrono::steady_clock::now();
  const auto last_round_start = test_begin + 19s;

  for(int r=0; r<MAX_ROUNDS; ++r) {
    if(std::chrono::steady_clock::now() >= last_round_start) {
      stop.store(true);
      start_round.store(MAX_ROUNDS + 1);
      go_commit.store(MAX_ROUNDS + 1);
      start_round.notify_all();
      go_commit.notify_all();
      for(auto& t : threads) {
        t.join();
      }
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    prepared.store(0);
    entering_commit.store(0);
    woke.store(0);

    start_round.store(r);
    start_round.notify_all();

    auto deadline = std::chrono::steady_clock::now() + 5s;

    if(!wait_until_pred([&] { return prepared.load() == static_cast<int>(N); }, deadline)) {
      fail("timeout waiting for all threads to prepare_wait");
    }

    if(notifier.num_waiters() != N) {
      std::fprintf(
        stderr,
        "waiter count after prepare_wait: expected %zu got %zu\n",
        N,
        notifier.num_waiters()
      );
      fail("wrong waiter count after prepare_wait");
    }

    go_commit.store(r);
    go_commit.notify_all();

    deadline = std::chrono::steady_clock::now() + 5s;

    if(!wait_until_pred([&] { return entering_commit.load() == static_cast<int>(N); }, deadline)) {
      fail("timeout waiting for all threads to enter commit_wait");
    }

    // At this point every worker has passed the last instruction before
    // commit_wait.  Give them time to execute into the blocking wait so the
    // following notify_all is issued only after the waiter set is committed.
    std::this_thread::sleep_for(1ms);

    if(woke.load() != 0) {
      fail("thread woke before notification");
    }

    if(notifier.num_waiters() != N) {
      std::fprintf(
        stderr,
        "committed waiter count before notify_all: expected %zu got %zu\n",
        N,
        notifier.num_waiters()
      );
      fail("wrong committed waiter count before notify_all");
    }

    notifier.notify_all();

    deadline = std::chrono::steady_clock::now() + 5s;

    if(!wait_until_pred([&] { return woke.load() == static_cast<int>(N); }, deadline)) {
      std::fprintf(
        stderr,
        "woken after notify_all timeout: expected %zu got %d\n",
        N,
        woke.load()
      );
      fail("deadlock or lost wakeup after notify_all");
    }

    if(woke.load() != static_cast<int>(N)) {
      std::fprintf(
        stderr,
        "woken after notify_all: expected %zu got %d\n",
        N,
        woke.load()
      );
      fail("notify_all woke the wrong number of threads");
    }

    if(notifier.num_waiters() != 0) {
      std::fprintf(
        stderr,
        "waiter count after wakeup: expected 0 got %zu\n",
        notifier.num_waiters()
      );
      fail("waiters remained after all threads reported wakeup");
    }
  }

  stop.store(true);
  start_round.store(MAX_ROUNDS + 1);
  go_commit.store(MAX_ROUNDS + 1);
  start_round.notify_all();
  go_commit.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(woke.load() != static_cast<int>(N)) {
    fail("final round woke the wrong number of threads");
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still has waiters at test end");
  }

  return 0;
}

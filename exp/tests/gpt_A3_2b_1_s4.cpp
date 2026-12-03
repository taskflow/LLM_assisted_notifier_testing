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

  static constexpr int NTHREADS = 32;
  static constexpr int MAX_ROUNDS = 3000;

  tf::AtomicNotifier notifier(static_cast<size_t>(NTHREADS));

  std::atomic<int> start_round{0};
  std::atomic<int> commit_round{0};

  std::atomic<int> prepared{0};
  std::atomic<int> entered_commit{0};
  std::atomic<int> woke{0};
  std::atomic<int> done{0};

  std::vector<std::thread> threads;
  threads.reserve(NTHREADS);

  for(int tid = 0; tid < NTHREADS; ++tid) {
    threads.emplace_back([&, tid] {
      int local_round = 0;

      for(;;) {
        int r = start_round.load();

        while(r == local_round) {
          std::this_thread::yield();
          r = start_round.load();
        }

        if(r < 0) {
          return;
        }

        notifier.prepare_wait(static_cast<size_t>(tid));
        prepared.fetch_add(1);

        while(commit_round.load() < r) {
          std::this_thread::yield();
        }

        entered_commit.fetch_add(1);

        notifier.commit_wait(static_cast<size_t>(tid));

        woke.fetch_add(1);
        done.fetch_add(1);

        local_round = r;
      }
    });
  }

  const auto hard_deadline = clock::now() + std::chrono::seconds(23);

  auto print_detail = [&](int round, const char* where) {
    std::fprintf(
      stderr,
      "DETAIL round=%d where=%s prepared=%d entered_commit=%d woke=%d done=%d waiters=%zu\n",
      round,
      where,
      prepared.load(),
      entered_commit.load(),
      woke.load(),
      done.load(),
      notifier.num_waiters()
    );
  };

  auto wait_until = [&](int round, const char* where, auto pred) {
    while(!pred()) {
      if(clock::now() >= hard_deadline) {
        print_detail(round, where);
        fail("timeout waiting for notifier progress");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  };

  int completed_rounds = 0;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(clock::now() + std::chrono::seconds(1) >= hard_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    prepared.store(0);
    entered_commit.store(0);
    woke.store(0);
    done.store(0);

    start_round.store(round);

    wait_until(round, "all waiters prepared", [&] {
      return prepared.load() == NTHREADS;
    });

    wait_until(round, "waiter count committed", [&] {
      return notifier.num_waiters() == static_cast<size_t>(NTHREADS);
    });

    commit_round.store(round);

    wait_until(round, "all waiters entered commit_wait", [&] {
      return entered_commit.load() == NTHREADS;
    });

    std::this_thread::sleep_for(std::chrono::microseconds(100));

    if(woke.load() != 0) {
      print_detail(round, "pre-notify wake");
      fail("a waiter woke before notification");
    }

    if(notifier.num_waiters() != static_cast<size_t>(NTHREADS)) {
      print_detail(round, "pre-notify waiter count");
      fail("unexpected waiter count before notification");
    }

    notifier.notify_all();

    wait_until(round, "all waiters woke", [&] {
      return done.load() == NTHREADS;
    });

    if(woke.load() != NTHREADS) {
      print_detail(round, "wrong wake count");
      fail("wrong number of waiters woke");
    }

    if(notifier.num_waiters() != 0) {
      print_detail(round, "post-round waiter count");
      fail("waiter count did not return to zero");
    }

    completed_rounds = round;
  }

  start_round.store(-1);

  for(auto& t : threads) {
    t.join();
  }

  if(completed_rounds == 0) {
    fail("test made no progress before time budget expired");
  }

  return 0;
}

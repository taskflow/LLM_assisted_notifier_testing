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

static constexpr int W = 16;
static constexpr int MAX_ROUNDS = 2000;

static void pause_briefly() {
  std::this_thread::yield();
}

static Clock::time_point stage_deadline(Clock::time_point hard_deadline) {
  auto d = Clock::now() + std::chrono::seconds(3);
  return (hard_deadline < d) ? hard_deadline : d;
}

static void wait_all_committed(
  tf::NonblockingNotifier& notifier,
  std::atomic<int>& woke,
  std::atomic<int>& done,
  Clock::time_point deadline
) {
  while(Clock::now() < deadline) {
    if(woke.load(std::memory_order_acquire) != 0 ||
       done.load(std::memory_order_acquire) != 0) {
      fail("waiter returned before any notification");
    }
    if(notifier.num_waiters() == static_cast<size_t>(W)) {
      return;
    }
    pause_briefly();
  }
  fail("timeout waiting for all threads to enter committed waiter state");
}

static void wait_waiter_count_after_notify(
  tf::NonblockingNotifier& notifier,
  size_t expected,
  Clock::time_point deadline
) {
  while(Clock::now() < deadline) {
    size_t n = notifier.num_waiters();
    if(n < expected) {
      fail("more waiters were signaled than expected");
    }
    if(n == expected) {
      return;
    }
    pause_briefly();
  }
  fail("fewer waiters were signaled than expected");
}

static void wait_woke_count(
  std::atomic<int>& woke,
  int expected,
  Clock::time_point deadline
) {
  while(Clock::now() < deadline) {
    int v = woke.load(std::memory_order_acquire);
    if(v > expected) {
      fail("more threads returned from wait than expected");
    }
    if(v == expected) {
      return;
    }
    pause_briefly();
  }
  fail("timeout waiting for expected number of threads to wake");
}

static void wait_done_count(
  std::atomic<int>& done,
  int expected,
  Clock::time_point deadline
) {
  while(Clock::now() < deadline) {
    int v = done.load(std::memory_order_acquire);
    if(v > expected) {
      fail("more threads completed the round than expected");
    }
    if(v == expected) {
      return;
    }
    pause_briefly();
  }
  fail("timeout waiting for round completion");
}

static void run_notify_all_round(
  tf::NonblockingNotifier& notifier,
  std::atomic<int>& woke,
  std::atomic<int>& done,
  Clock::time_point hard_deadline
) {
  notifier.notify_all();

  wait_waiter_count_after_notify(notifier, 0, stage_deadline(hard_deadline));
  wait_woke_count(woke, W, stage_deadline(hard_deadline));
  wait_done_count(done, W, stage_deadline(hard_deadline));
}

static void run_notify_one_burst_round(
  tf::NonblockingNotifier& notifier,
  std::atomic<int>& woke,
  std::atomic<int>& done,
  Clock::time_point hard_deadline
) {
  for(int i = 0; i < W; ++i) {
    notifier.notify_one();
  }

  wait_waiter_count_after_notify(notifier, 0, stage_deadline(hard_deadline));
  wait_woke_count(woke, W, stage_deadline(hard_deadline));
  wait_done_count(done, W, stage_deadline(hard_deadline));
}

static void run_notify_one_step_round(
  tf::NonblockingNotifier& notifier,
  std::atomic<int>& woke,
  std::atomic<int>& done,
  Clock::time_point hard_deadline
) {
  for(int i = 0; i < W; ++i) {
    notifier.notify_one();

    wait_waiter_count_after_notify(
      notifier,
      static_cast<size_t>(W - i - 1),
      stage_deadline(hard_deadline)
    );
    wait_woke_count(woke, i + 1, stage_deadline(hard_deadline));
  }

  wait_done_count(done, W, stage_deadline(hard_deadline));
}

static void run_notify_n_partial_round(
  tf::NonblockingNotifier& notifier,
  std::atomic<int>& woke,
  std::atomic<int>& done,
  int n,
  Clock::time_point hard_deadline
) {
  notifier.notify_n(static_cast<size_t>(n));

  wait_waiter_count_after_notify(
    notifier,
    static_cast<size_t>(W - n),
    stage_deadline(hard_deadline)
  );
  wait_woke_count(woke, n, stage_deadline(hard_deadline));

  notifier.notify_all();

  wait_waiter_count_after_notify(notifier, 0, stage_deadline(hard_deadline));
  wait_woke_count(woke, W, stage_deadline(hard_deadline));
  wait_done_count(done, W, stage_deadline(hard_deadline));
}

int main() {
  tf::NonblockingNotifier notifier(W);

  std::atomic<int> phase {0};
  std::atomic<bool> stop {false};
  std::atomic<int> woke {0};
  std::atomic<int> done {0};

  std::vector<std::thread> threads;
  threads.reserve(W);

  for(int id = 0; id < W; ++id) {
    threads.emplace_back([&, id] {
      int seen = 0;

      for(;;) {
        int p = phase.load(std::memory_order_acquire);
        while(p == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          phase.wait(p, std::memory_order_relaxed);
          p = phase.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        seen = p;

        notifier.prepare_wait(static_cast<size_t>(id));
        notifier.commit_wait(static_cast<size_t>(id));

        int w = woke.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(w > W) {
          fail("too many wake returns in one round");
        }

        int d = done.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(d > W) {
          fail("too many completed waiters in one round");
        }
      }
    });
  }

  auto start = Clock::now();
  auto soft_end = start + std::chrono::seconds(20);
  auto hard_deadline = start + std::chrono::seconds(24);

  for(int round = 1; round <= MAX_ROUNDS && Clock::now() < soft_end; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    woke.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    phase.store(round, std::memory_order_release);
    phase.notify_all();

    wait_all_committed(
      notifier,
      woke,
      done,
      stage_deadline(hard_deadline)
    );

    switch(round % 6) {
      case 0:
        run_notify_all_round(notifier, woke, done, hard_deadline);
        break;
      case 1:
        run_notify_one_burst_round(notifier, woke, done, hard_deadline);
        break;
      case 2:
        run_notify_one_step_round(notifier, woke, done, hard_deadline);
        break;
      case 3:
        run_notify_n_partial_round(notifier, woke, done, W / 2, hard_deadline);
        break;
      case 4:
        run_notify_n_partial_round(notifier, woke, done, W - 1, hard_deadline);
        break;
      default:
        run_notify_n_partial_round(notifier, woke, done, 1, hard_deadline);
        break;
    }

    if(woke.load(std::memory_order_acquire) != W) {
      fail("round ended with wrong number of wake returns");
    }
    if(done.load(std::memory_order_acquire) != W) {
      fail("round ended with wrong number of completed waiters");
    }
    if(notifier.num_waiters() != 0) {
      fail("round ended with waiters still committed");
    }
  }

  stop.store(true, std::memory_order_release);
  phase.fetch_add(1, std::memory_order_acq_rel);
  phase.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("test ended with waiters still committed");
  }

  return 0;
}

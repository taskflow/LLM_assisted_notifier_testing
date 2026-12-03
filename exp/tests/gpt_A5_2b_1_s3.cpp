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

namespace {

constexpr int MAX_ROUNDS = 1000;

void wait_counter_exact(
  std::atomic<int>& counter,
  int expected,
  std::chrono::steady_clock::time_point deadline,
  const char* too_many,
  const char* timed_out
) {
  while(std::chrono::steady_clock::now() < deadline) {
    int v = counter.load(std::memory_order_acquire);
    if(v == expected) {
      return;
    }
    if(v > expected) {
      fail(too_many);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  fail(timed_out);
}

}  // namespace

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  int N = hc ? static_cast<int>(hc) : 8;
  if(N < 2) {
    N = 2;
  }
  if(N > 16) {
    N = 16;
  }

  tf::AtomicNotifier notifier(static_cast<size_t>(N));

  std::atomic<int> current_round {0};
  std::atomic<int> commit_round  {0};
  std::atomic<int> prepared      {0};
  std::atomic<int> committing    {0};
  std::atomic<int> woke          {0};

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(N));

  for(int i=0; i<N; ++i) {
    threads.emplace_back([&, i] {
      for(int r=1; r<=MAX_ROUNDS; ++r) {
        while(true) {
          int cr = current_round.load(std::memory_order_acquire);
          if(cr >= r) {
            break;
          }
          current_round.wait(cr, std::memory_order_relaxed);
        }

        notifier.prepare_wait(static_cast<size_t>(i));

        prepared.fetch_add(1, std::memory_order_release);
        prepared.notify_all();

        while(true) {
          int gr = commit_round.load(std::memory_order_acquire);
          if(gr >= r) {
            break;
          }
          commit_round.wait(gr, std::memory_order_relaxed);
        }

        committing.fetch_add(1, std::memory_order_release);
        committing.notify_all();

        notifier.commit_wait(static_cast<size_t>(i));

        woke.fetch_add(1, std::memory_order_release);
        woke.notify_all();
      }
    });
  }

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_relaxed);
    committing.store(0, std::memory_order_relaxed);
    woke.store(0, std::memory_order_relaxed);

    current_round.store(r, std::memory_order_release);
    current_round.notify_all();

    wait_counter_exact(
      prepared,
      N,
      std::chrono::steady_clock::now() + std::chrono::seconds(3),
      "more threads prepared than expected",
      "timeout while waiting for all threads to prepare_wait"
    );

    if(notifier.num_waiters() != static_cast<size_t>(N)) {
      fail("not all threads are registered as waiters after prepare_wait");
    }

    commit_round.store(r, std::memory_order_release);
    commit_round.notify_all();

    wait_counter_exact(
      committing,
      N,
      std::chrono::steady_clock::now() + std::chrono::seconds(3),
      "more threads entered committed state than expected",
      "timeout while forcing all threads into committed waiter state"
    );

    if(notifier.num_waiters() != static_cast<size_t>(N)) {
      fail("waiter count changed before notification");
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(1));

    if(woke.load(std::memory_order_acquire) != 0) {
      fail("a thread woke before notify_all");
    }

    if(notifier.num_waiters() != static_cast<size_t>(N)) {
      fail("waiter count changed while all threads should be committed");
    }

    notifier.notify_all();

    wait_counter_exact(
      woke,
      N,
      std::chrono::steady_clock::now() + std::chrono::seconds(3),
      "more threads woke than expected",
      "lost wakeup or deadlock after notify_all"
    );

    if(notifier.num_waiters() != 0) {
      fail("not all waiters deregistered after waking");
    }
  }

  for(auto& t : threads) {
    t.join();
  }

  if(woke.load(std::memory_order_acquire) != N) {
    fail("final wake count is not the expected value");
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still has waiters at test end");
  }

  return 0;
}

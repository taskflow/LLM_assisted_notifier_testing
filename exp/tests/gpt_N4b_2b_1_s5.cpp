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
  using namespace std::chrono;

  constexpr int N = 8;
  constexpr int ROUNDS = 1000;
  constexpr auto PHASE_TIMEOUT = milliseconds(3000);
  constexpr auto EXTRA_WAKE_GRACE = milliseconds(3);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> round{-1};
  std::atomic<bool> predicate{false};
  std::atomic<int> woke{0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(int tid = 0; tid < N; ++tid) {
    threads.emplace_back([&, tid] {
      for(int r = 0; r < ROUNDS; ++r) {
        for(;;) {
          int seen = round.load(std::memory_order_acquire);
          if(seen == r) {
            break;
          }
          if(seen > r) {
            fail("worker observed skipped round");
          }
          std::this_thread::yield();
        }

        if(predicate.load(std::memory_order_acquire)) {
          fail("predicate was true before waiter prepared");
        }

        notifier.prepare_wait(static_cast<size_t>(tid));

        if(predicate.load(std::memory_order_acquire)) {
          notifier.cancel_wait(static_cast<size_t>(tid));
          fail("predicate became true before commit phase");
        }

        notifier.commit_wait(static_cast<size_t>(tid));

        if(!predicate.load(std::memory_order_acquire)) {
          fail("commit_wait returned before notification");
        }

        int after = woke.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(after > N) {
          fail("more threads woke than exist");
        }
      }
    });
  }

  auto wait_until_committed = [&] {
    auto deadline = steady_clock::now() + PHASE_TIMEOUT;
    while(notifier.num_waiters() != static_cast<size_t>(N)) {
      if(steady_clock::now() >= deadline) {
        fail("timeout waiting for all threads to enter committed waiter state");
      }
      std::this_thread::yield();
    }
  };

  auto wait_woke_exactly = [&](int expected, const char* why_timeout, const char* why_too_many) {
    auto deadline = steady_clock::now() + PHASE_TIMEOUT;
    for(;;) {
      int n = woke.load(std::memory_order_acquire);
      if(n > expected) {
        fail(why_too_many);
      }
      if(n == expected) {
        return;
      }
      if(steady_clock::now() >= deadline) {
        fail(why_timeout);
      }
      std::this_thread::yield();
    }
  };

  for(int r = 0; r < ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);

    woke.store(0, std::memory_order_release);
    predicate.store(false, std::memory_order_release);

    round.store(r, std::memory_order_release);

    // Requirement 1: do not notify until every worker is fully committed.
    wait_until_committed();

    predicate.store(true, std::memory_order_release);

    const int mode = r % 3;

    if(mode == 0) {
      notifier.notify_all();
      wait_woke_exactly(
        N,
        "timeout after notify_all; probable lost wakeup",
        "notify_all woke more than the expected number of threads"
      );
    }
    else if(mode == 1) {
      for(int i = 0; i < N; ++i) {
        notifier.notify_one();
      }
      wait_woke_exactly(
        N,
        "timeout after N notify_one calls; probable lost wakeup",
        "N notify_one calls woke more than the expected number of threads"
      );
    }
    else {
      int expected = 1 + (r % (N - 1));

      notifier.notify_n(static_cast<size_t>(expected));

      wait_woke_exactly(
        expected,
        "timeout after notify_n; probable lost wakeup",
        "notify_n woke more than the requested number of threads"
      );

      auto grace_deadline = steady_clock::now() + EXTRA_WAKE_GRACE;
      while(steady_clock::now() < grace_deadline) {
        if(woke.load(std::memory_order_acquire) != expected) {
          fail("notify_n allowed an unexpected extra waiter to wake");
        }
        std::this_thread::yield();
      }

      notifier.notify_all();

      wait_woke_exactly(
        N,
        "timeout during notify_n cleanup notify_all; probable lost wakeup",
        "cleanup notify_all woke more than the expected total number of threads"
      );
    }

    if(woke.load(std::memory_order_acquire) != N) {
      fail("round ended with wrong number of woken threads");
    }
  }

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

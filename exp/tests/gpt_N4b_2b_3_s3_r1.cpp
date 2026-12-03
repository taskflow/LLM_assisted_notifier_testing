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

template <typename Pred>
bool spin_until(Pred&& pred, std::chrono::steady_clock::time_point deadline) {
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

int main() {
  using clock = std::chrono::steady_clock;

  constexpr int ROUNDS = 50;
  constexpr auto SETUP_TIMEOUT = std::chrono::seconds(2);
  constexpr auto GRACE_PERIOD = std::chrono::milliseconds(10);
  constexpr auto WAKE_TIMEOUT = std::chrono::seconds(2);

  const auto global_deadline = clock::now() + std::chrono::seconds(23);

  const size_t N = [] {
    unsigned hc = std::thread::hardware_concurrency();
    size_t n = hc ? static_cast<size_t>(hc) * 4 : 16;
    if(n < 8) {
      n = 8;
    }
    if(n > 64) {
      n = 64;
    }
    return n;
  }();

  for(int round = 1; round <= ROUNDS; ++round) {
    if(clock::now() >= global_deadline) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(N);

    std::atomic<bool> predicate {false};
    std::atomic<bool> allow_commit {false};

    std::atomic<int> ready {0};     // prepared and waiting at the barrier
    std::atomic<int> entered {0};   // passed the final false-predicate check
    std::atomic<int> returned {0};  // returned from commit_wait or canceled during cleanup

    std::vector<std::thread> threads;
    threads.reserve(N);

    for(size_t i = 0; i < N; ++i) {
      threads.emplace_back([&, i] {
        if(predicate.load(std::memory_order_acquire)) {
          returned.fetch_add(1, std::memory_order_release);
          return;
        }

        notifier.prepare_wait(i);

        if(predicate.load(std::memory_order_acquire)) {
          notifier.cancel_wait(i);
          returned.fetch_add(1, std::memory_order_release);
          return;
        }

        ready.fetch_add(1, std::memory_order_acq_rel);

        while(!allow_commit.load(std::memory_order_acquire)) {
          if(predicate.load(std::memory_order_acquire)) {
            notifier.cancel_wait(i);
            returned.fetch_add(1, std::memory_order_release);
            return;
          }
          std::this_thread::yield();
        }

        // If the main thread had to clean up before allowing the actual test,
        // do not enter commit_wait after the predicate became true.
        if(predicate.load(std::memory_order_acquire)) {
          notifier.cancel_wait(i);
          returned.fetch_add(1, std::memory_order_release);
          return;
        }

        entered.fetch_add(1, std::memory_order_acq_rel);

        notifier.commit_wait(i);

        // The main thread has not notified yet during the detection window.
        // Therefore, any increment observed before notification is a bug.
        returned.fetch_add(1, std::memory_order_release);
      });
    }

    auto cleanup_and_join = [&] {
      predicate.store(true, std::memory_order_release);
      notifier.notify_all();
      for(auto& t : threads) {
        if(t.joinable()) {
          t.join();
        }
      }
    };

    auto setup_deadline = clock::now() + SETUP_TIMEOUT;
    if(setup_deadline > global_deadline) {
      setup_deadline = global_deadline;
    }

    if(!spin_until([&] {
          return ready.load(std::memory_order_acquire) == static_cast<int>(N);
        }, setup_deadline)) {
      cleanup_and_join();
      return 0;
    }

    allow_commit.store(true, std::memory_order_release);

    auto enter_deadline = clock::now() + SETUP_TIMEOUT;
    if(enter_deadline > global_deadline) {
      enter_deadline = global_deadline;
    }

    while(entered.load(std::memory_order_acquire) != static_cast<int>(N)) {
      if(returned.load(std::memory_order_acquire) != 0) {
        fail("commit_wait returned before any notification");
      }
      if(clock::now() >= enter_deadline) {
        cleanup_and_join();
        return 0;
      }
      std::this_thread::yield();
    }

    // All waiters have passed their last false-predicate check and are now
    // racing into commit_wait.  A correct notifier must keep them blocked until
    // the notification below.  The buggy >= epoch check returns immediately.
    auto grace_deadline = clock::now() + GRACE_PERIOD;
    while(clock::now() < grace_deadline) {
      if(returned.load(std::memory_order_acquire) != 0) {
        fail("commit_wait returned while predicate was false and no notify occurred");
      }
      std::this_thread::yield();
    }

    predicate.store(true, std::memory_order_release);
    notifier.notify_all();

    auto wake_deadline = clock::now() + WAKE_TIMEOUT;
    if(wake_deadline > global_deadline) {
      wake_deadline = global_deadline;
    }

    if(!spin_until([&] {
          return returned.load(std::memory_order_acquire) == static_cast<int>(N);
        }, wake_deadline)) {
      fail("waiters did not return after notify_all");
    }

    for(auto& t : threads) {
      t.join();
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter remained committed after notification");
    }
  }

  return 0;
}

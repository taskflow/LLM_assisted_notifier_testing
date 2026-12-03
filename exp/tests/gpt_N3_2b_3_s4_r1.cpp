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

template <typename Pred>
bool wait_until_or_timeout(Pred&& pred, std::chrono::steady_clock::time_point deadline) {
  unsigned spins = 0;
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    if((++spins & 0x3ffu) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

void small_jitter(unsigned x) {
  switch(x & 7u) {
    case 0:
      std::this_thread::yield();
      break;
    case 1:
      for(volatile unsigned i = 0; i < 64; ++i) {}
      break;
    case 2:
      for(volatile unsigned i = 0; i < 256; ++i) {}
      break;
    default:
      break;
  }
}

}  // namespace

int main() {
  using namespace std::chrono_literals;

  constexpr int WAITERS = 16;
  constexpr int MAX_ROUNDS = 10000;

  const auto global_stop = std::chrono::steady_clock::now() + 20s;

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() >= global_stop) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(WAITERS);

    std::atomic<bool> predicate {false};
    std::atomic<bool> go {false};
    std::atomic<int> ready_waiters {0};
    std::atomic<int> ready_notifiers {0};
    std::atomic<int> done {0};

    std::vector<std::thread> waiters;
    std::vector<std::thread> notifiers;
    waiters.reserve(WAITERS);
    notifiers.reserve(WAITERS);

    for(int i = 0; i < WAITERS; ++i) {
      waiters.emplace_back([&, i] {
        if(predicate.load(std::memory_order_acquire)) {
          fail("predicate unexpectedly true before prepare_wait");
        }

        notifier.prepare_wait(static_cast<size_t>(i));

        // This re-check must happen while main still keeps the predicate false.
        if(predicate.load(std::memory_order_acquire)) {
          fail("predicate became true before waiter completed the post-prepare check");
        }

        ready_waiters.fetch_add(1, std::memory_order_release);

        while(!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        // Vary the exact commit/notify overlap from round to round.
        small_jitter(static_cast<unsigned>(round * 17 + i * 5));

        notifier.commit_wait(static_cast<size_t>(i));

        if(!predicate.load(std::memory_order_acquire)) {
          fail("commit_wait returned but predicate is not visible");
        }

        done.fetch_add(1, std::memory_order_release);
      });
    }

    for(int i = 0; i < WAITERS; ++i) {
      notifiers.emplace_back([&, i] {
        ready_notifiers.fetch_add(1, std::memory_order_release);

        while(!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        // Vary the exact commit/notify overlap from round to round.
        small_jitter(static_cast<unsigned>(round * 29 + i * 11 + 3));

        notifier.notify_one();
      });
    }

    auto deadline = std::chrono::steady_clock::now() + 5s;

    if(!wait_until_or_timeout([&] {
      return ready_waiters.load(std::memory_order_acquire) == WAITERS &&
             ready_notifiers.load(std::memory_order_acquire) == WAITERS;
    }, deadline)) {
      fail("threads did not all reach the start barrier");
    }

    // All waiters are now in the pre-waiting stage and have completed their
    // required post-prepare predicate check.  Release waiters and notifiers
    // together so notify_one races with commit_wait instead of being serialized
    // before it.
    predicate.store(true, std::memory_order_release);
    go.store(true, std::memory_order_release);

    if(!wait_until_or_timeout([&] {
      return done.load(std::memory_order_acquire) == WAITERS;
    }, deadline)) {
      std::fprintf(
        stderr,
        "timeout details: done=%d ready_waiters=%d ready_notifiers=%d num_waiters=%zu\n",
        done.load(std::memory_order_relaxed),
        ready_waiters.load(std::memory_order_relaxed),
        ready_notifiers.load(std::memory_order_relaxed),
        notifier.num_waiters()
      );
      fail("lost wakeup: not all waiters returned after matching notify_one calls");
    }

    for(auto& t : notifiers) {
      t.join();
    }

    for(auto& t : waiters) {
      t.join();
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier reports committed waiters after all waiters returned");
    }
  }

  return 0;
}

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

  // Use fewer active waiters than notifier.size(), so notify_n(ACTIVE) must not
  // be redirected to notify_all().  The unused slot is intentional.
  constexpr size_t COMMITTED = 8;
  constexpr size_t PREWAIT   = 8;
  constexpr size_t ACTIVE    = COMMITTED + PREWAIT;
  constexpr size_t CAPACITY  = ACTIVE + 1;

  constexpr int MAX_ROUNDS = 10000;

  const auto test_begin = clock::now();
  const auto soft_deadline = test_begin + std::chrono::seconds(20);
  const auto hard_deadline = test_begin + std::chrono::seconds(24);

  auto bounded_deadline = [&] {
    auto d = clock::now() + std::chrono::seconds(4);
    return d < hard_deadline ? d : hard_deadline;
  };

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(clock::now() >= soft_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    tf::NonblockingNotifier notifier(CAPACITY);

    std::atomic<bool> start_committed {false};
    std::atomic<bool> start_prewait   {false};
    std::atomic<bool> release_prewait {false};

    std::atomic<int> prewait_ready {0};
    std::atomic<int> woke {0};

    std::vector<std::thread> threads;
    threads.reserve(ACTIVE);

    for(size_t id = 0; id < ACTIVE; ++id) {
      threads.emplace_back([&, id] {
        if(id < COMMITTED) {
          while(!start_committed.load(std::memory_order_acquire)) {
            std::this_thread::yield();
          }

          notifier.prepare_wait(id);
          notifier.commit_wait(id);
        }
        else {
          while(!start_prewait.load(std::memory_order_acquire)) {
            std::this_thread::yield();
          }

          notifier.prepare_wait(id);
          prewait_ready.fetch_add(1, std::memory_order_seq_cst);

          // Stay in the pre-waiting stage until the main thread has issued the
          // notification.  This deliberately creates a mixed state:
          //   - COMMITTED threads are already parked on the waiter stack.
          //   - PREWAIT threads are counted as prewaiters but not committed yet.
          while(!release_prewait.load(std::memory_order_acquire)) {
            std::this_thread::yield();
          }

          notifier.commit_wait(id);
        }

        int n = woke.fetch_add(1, std::memory_order_seq_cst) + 1;
        if(n > static_cast<int>(ACTIVE)) {
          fail("more threads woke than active waiters");
        }
      });
    }

    start_committed.store(true, std::memory_order_release);

    {
      const auto deadline = bounded_deadline();

      for(;;) {
        size_t nw = notifier.num_waiters();

        if(nw == COMMITTED) {
          break;
        }

        if(nw > COMMITTED) {
          fail("too many committed waiters before prewaiters were started");
        }

        if(clock::now() >= deadline) {
          fail("timeout waiting for committed waiters to park");
        }

        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    }

    start_prewait.store(true, std::memory_order_release);

    {
      const auto deadline = bounded_deadline();

      for(;;) {
        int pr = prewait_ready.load(std::memory_order_seq_cst);
        size_t nw = notifier.num_waiters();

        if(nw > COMMITTED) {
          fail("a prewaiter committed before being released");
        }

        if(pr == static_cast<int>(PREWAIT) && nw == COMMITTED) {
          break;
        }

        if(clock::now() >= deadline) {
          fail("timeout waiting for mixed committed/prewaiter state");
        }

        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    }

    // This is the important part missing from the original test:
    // notify_n is asked to wake all ACTIVE waiters while the notifier contains
    // both committed waiters and prewaiters.  A correct implementation must
    // consume the prewaiters and continue waking committed waiters as well.
    notifier.notify_n(ACTIVE);

    release_prewait.store(true, std::memory_order_release);

    {
      const auto deadline = bounded_deadline();

      for(;;) {
        int n = woke.load(std::memory_order_seq_cst);

        if(n > static_cast<int>(ACTIVE)) {
          fail("too many threads woke after notify_n");
        }

        if(n == static_cast<int>(ACTIVE)) {
          break;
        }

        if(clock::now() >= deadline) {
          fail("notify_n failed to wake all waiters in mixed committed/prewaiter state");
        }

        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    }

    for(auto& t : threads) {
      t.join();
    }
  }

  return 0;
}

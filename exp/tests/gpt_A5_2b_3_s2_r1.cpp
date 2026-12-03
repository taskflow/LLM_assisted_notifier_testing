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

#include <algorithm>
#include <cstdint>
#include <memory>

#if defined(__x86_64__) || defined(__i386__)
  #include <immintrin.h>
#endif

using Clock = std::chrono::steady_clock;

static inline void cpu_relax(unsigned n = 1) {
  for(unsigned i = 0; i < n; ++i) {
#if defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
  }
}

struct Lane {

  explicit Lane(int i) : id(i), notifier(2) {
    for(auto& x : noise) {
      x.store(0, std::memory_order_relaxed);
    }
  }

  int id;
  tf::AtomicNotifier notifier;

  std::atomic<bool> predicate {false};
  std::atomic<bool> stop {false};

  // Iteration protocol:
  //
  //   waiter:
  //     wait previous notify is complete
  //     predicate = false
  //     start_iter = i
  //     observe predicate == false
  //     ready_iter = i
  //     prepare_wait / re-check / commit_wait
  //     completed_iter = i
  //
  //   notifier:
  //     wait start_iter == i
  //     wait ready_iter == i
  //     predicate = true
  //     notify_one or notify_n(1)
  //     notified_iter = i
  //     wait completed_iter == i
  //
  // There is intentionally no notifier->waiter synchronization between
  // predicate=true/notify and the waiter's prepare/re-check sequence.
  std::atomic<std::uint64_t> start_iter {0};
  std::atomic<std::uint64_t> ready_iter {0};
  std::atomic<std::uint64_t> notified_iter {0};
  std::atomic<std::uint64_t> completed_iter {0};

  // Used only to create store-buffer pressure in the notifying thread.
  alignas(64) std::atomic<std::uint64_t> noise[128];
};

static bool wait_at_least(
  const std::atomic<std::uint64_t>& x,
  std::uint64_t target,
  const std::atomic<bool>& stop
) {
  while(x.load(std::memory_order_acquire) < target) {
    if(stop.load(std::memory_order_acquire)) {
      return false;
    }
    cpu_relax();
  }
  return true;
}

static void waiter_thread(Lane* lane, std::atomic<int>* exited) {

  constexpr std::uint64_t MAX_ITERS = 1000000000ull;

  for(std::uint64_t iter = 1; iter <= MAX_ITERS; ++iter) {

    // Do not reset the predicate for the next iteration until the previous
    // notification has actually been issued.
    if(iter > 1) {
      if(!wait_at_least(lane->notified_iter, iter - 1, lane->stop)) {
        break;
      }
    }

    if(lane->stop.load(std::memory_order_acquire)) {
      break;
    }

    if(lane->notifier.num_waiters() != 0) {
      fail("waiter count leaked from a previous iteration");
    }

    lane->predicate.store(false, std::memory_order_release);
    lane->start_iter.store(iter, std::memory_order_release);

    // This is the first predicate check in the normal protocol.
    if(lane->predicate.load(std::memory_order_acquire)) {
      fail("predicate was true immediately after reset");
    }

    // Tell the notifier that the first predicate check has observed false.
    // The notifier will now race with prepare_wait and the second predicate
    // check.  This waiter->notifier synchronization does not publish the
    // notifier's later predicate store back to the waiter.
    lane->ready_iter.store(iter, std::memory_order_release);

    // Vary the size of the window between the first false predicate check and
    // prepare_wait.  Some iterations allow the waiter to win; others give the
    // notifier just enough time to store the predicate and inspect _state
    // before the waiter count is visible.
    unsigned delay = static_cast<unsigned>(
      ((iter * 37u) + (static_cast<unsigned>(lane->id) * 101u)) & 4095u
    );
    if((iter & 7u) == 0u) {
      delay >>= 4;
    }
    cpu_relax(delay);

    lane->notifier.prepare_wait(0);

    if(lane->predicate.load(std::memory_order_acquire)) {
      lane->notifier.cancel_wait(0);
    }
    else {
      lane->notifier.commit_wait(0);
    }

    if(!lane->predicate.load(std::memory_order_acquire)) {
      fail("wait completed while predicate was still false");
    }

    lane->completed_iter.store(iter, std::memory_order_release);
  }

  exited->fetch_add(1, std::memory_order_acq_rel);
}

static void notifier_thread(Lane* lane, std::atomic<int>* exited) {

  constexpr std::uint64_t MAX_ITERS = 1000000000ull;

  for(std::uint64_t iter = 1; iter <= MAX_ITERS; ++iter) {

    // If no new iteration has been started, stop cleanly.
    while(lane->start_iter.load(std::memory_order_acquire) < iter) {
      if(lane->stop.load(std::memory_order_acquire)) {
        exited->fetch_add(1, std::memory_order_acq_rel);
        return;
      }
      cpu_relax();
    }

    // Once the waiter has started this iteration it will publish ready_iter,
    // so do not abandon the iteration merely because stop became true.
    while(lane->ready_iter.load(std::memory_order_acquire) < iter) {
      cpu_relax();
    }

    // Fill the store buffer with unrelated stores before publishing the real
    // predicate.  A correct notifier fence must still make the predicate store
    // visible before deciding that there are no waiters.
    unsigned stores = 16u + static_cast<unsigned>(
      ((iter * 13u) + static_cast<unsigned>(lane->id)) & 63u
    );

    for(unsigned k = 0; k < stores; ++k) {
      lane->noise[(k * 17u + static_cast<unsigned>(lane->id)) & 127u].store(
        iter + k,
        std::memory_order_relaxed
      );
    }

    lane->predicate.store(true, std::memory_order_release);

    if(((iter + static_cast<unsigned>(lane->id)) & 1u) == 0u) {
      lane->notifier.notify_one();
    }
    else {
      // With notifier size 2, notify_n(1) exercises the notify_one path.
      lane->notifier.notify_n(1);
    }

    lane->notified_iter.store(iter, std::memory_order_release);

    // Wait for the waiter to finish before allowing the next iteration.
    // If stop is requested after the notification has been issued, it is safe
    // to leave; the waiter will complete on a correct implementation and exit
    // at the next iteration boundary.
    while(lane->completed_iter.load(std::memory_order_acquire) < iter) {
      if(lane->stop.load(std::memory_order_acquire)) {
        exited->fetch_add(1, std::memory_order_acq_rel);
        return;
      }
      cpu_relax();
    }
  }

  exited->fetch_add(1, std::memory_order_acq_rel);
}

int main() {

  const unsigned hc = std::max(2u, std::thread::hardware_concurrency());
  const int lanes = static_cast<int>(std::min(16u, std::max(2u, hc)));

  std::vector<std::unique_ptr<Lane>> lane_storage;
  lane_storage.reserve(static_cast<size_t>(lanes));

  for(int i = 0; i < lanes; ++i) {
    lane_storage.emplace_back(std::make_unique<Lane>(i));
  }

  std::atomic<int> exited {0};
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(2 * lanes));

  for(int i = 0; i < lanes; ++i) {
    threads.emplace_back(waiter_thread, lane_storage[i].get(), &exited);
    threads.emplace_back(notifier_thread, lane_storage[i].get(), &exited);
  }

  std::vector<bool> pending(static_cast<size_t>(lanes), false);
  std::vector<Clock::time_point> pending_since(static_cast<size_t>(lanes));

  const auto test_deadline = Clock::now() + std::chrono::seconds(18);
  const auto stop_deadline = test_deadline + std::chrono::seconds(5);
  const auto stall_timeout = std::chrono::seconds(5);

  int round = 0;

  while(Clock::now() < test_deadline) {

    std::fprintf(stderr, "ROUND %d\n", round++);
    std::fflush(stderr);

    const auto now = Clock::now();

    for(int i = 0; i < lanes; ++i) {
      Lane& lane = *lane_storage[static_cast<size_t>(i)];

      const auto n = lane.notified_iter.load(std::memory_order_acquire);
      const auto c = lane.completed_iter.load(std::memory_order_acquire);

      if(n > c) {
        if(!pending[static_cast<size_t>(i)]) {
          pending[static_cast<size_t>(i)] = true;
          pending_since[static_cast<size_t>(i)] = now;
        }
        else if(now - pending_since[static_cast<size_t>(i)] > stall_timeout) {
          std::fprintf(
            stderr,
            "lane %d stalled: notified=%llu completed=%llu waiters=%zu predicate=%d\n",
            i,
            static_cast<unsigned long long>(n),
            static_cast<unsigned long long>(c),
            lane.notifier.num_waiters(),
            lane.predicate.load(std::memory_order_acquire) ? 1 : 0
          );
          fail("waiter did not complete after notification");
        }
      }
      else {
        pending[static_cast<size_t>(i)] = false;
      }
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  for(auto& lane : lane_storage) {
    lane->stop.store(true, std::memory_order_release);
  }

  while(exited.load(std::memory_order_acquire) < 2 * lanes) {

    std::fprintf(stderr, "ROUND %d\n", round++);
    std::fflush(stderr);

    const auto now = Clock::now();

    for(int i = 0; i < lanes; ++i) {
      Lane& lane = *lane_storage[static_cast<size_t>(i)];

      const auto n = lane.notified_iter.load(std::memory_order_acquire);
      const auto c = lane.completed_iter.load(std::memory_order_acquire);

      if(n > c) {
        if(!pending[static_cast<size_t>(i)]) {
          pending[static_cast<size_t>(i)] = true;
          pending_since[static_cast<size_t>(i)] = now;
        }
        else if(now - pending_since[static_cast<size_t>(i)] > stall_timeout) {
          std::fprintf(
            stderr,
            "lane %d stalled during shutdown: notified=%llu completed=%llu waiters=%zu predicate=%d\n",
            i,
            static_cast<unsigned long long>(n),
            static_cast<unsigned long long>(c),
            lane.notifier.num_waiters(),
            lane.predicate.load(std::memory_order_acquire) ? 1 : 0
          );
          fail("waiter did not complete after notification");
        }
      }
      else {
        pending[static_cast<size_t>(i)] = false;
      }
    }

    if(now >= stop_deadline) {
      fail("workers did not stop within the bounded shutdown interval");
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  for(auto& t : threads) {
    t.join();
  }

  for(int i = 0; i < lanes; ++i) {
    if(lane_storage[static_cast<size_t>(i)]->notifier.num_waiters() != 0) {
      fail("waiter count nonzero after all workers exited");
    }
  }

  return 0;
}

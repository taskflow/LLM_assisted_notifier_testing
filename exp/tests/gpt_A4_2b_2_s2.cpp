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

  constexpr size_t W = 96;       // many waiters, so notify_one has choices
  constexpr int P = 12;          // concurrent notifier threads
  constexpr int K = 4;           // notifications per notifier per round
  constexpr int EXPECTED = P * K;
  constexpr int MAX_ROUNDS = 1000;

  // Leak the notifier intentionally. Some buggy variants leave internal waiter
  // counts nonzero after commit_wait; we do not want a destructor assertion to
  // obscure the behavioural result of this test.
  auto* notifier = new tf::AtomicNotifier(W);

  std::atomic<bool> stop_workers{false};
  std::atomic<bool> stop_notifiers{false};
  std::atomic<int> phase{0};
  std::atomic<int> notifier_done{0};
  std::atomic<unsigned long long> completed_waits{0};

  std::vector<std::atomic<unsigned char>> parked(W);
  for(size_t i = 0; i < W; ++i) {
    parked[i].store(0, std::memory_order_relaxed);
  }

  std::vector<std::thread> workers;
  workers.reserve(W);

  for(size_t i = 0; i < W; ++i) {
    workers.emplace_back([&, i] {
      while(!stop_workers.load(std::memory_order_acquire)) {
        notifier->prepare_wait(i);
        parked[i].store(1, std::memory_order_release);

        if(stop_workers.load(std::memory_order_acquire)) {
          parked[i].store(0, std::memory_order_release);
          notifier->cancel_wait(i);
          break;
        }

        notifier->commit_wait(i);

        parked[i].store(0, std::memory_order_release);
        completed_waits.fetch_add(1, std::memory_order_release);
      }
    });
  }

  std::vector<std::thread> notifiers;
  notifiers.reserve(P);

  for(int p = 0; p < P; ++p) {
    notifiers.emplace_back([&, p] {
      int seen = phase.load(std::memory_order_acquire);

      for(;;) {
        int ph;
        while((ph = phase.load(std::memory_order_acquire)) == seen) {
          if(stop_notifiers.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        seen = ph;

        if(stop_notifiers.load(std::memory_order_acquire)) {
          return;
        }

        for(int k = 0; k < K; ++k) {
          notifier->notify_one();

          // Encourage just-woken waiters to re-enter the wait path while other
          // notifier threads are still inside notify_one.
          if(((p + k) & 1) == 0) {
            std::this_thread::yield();
          }
        }

        notifier_done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  auto count_parked = [&] {
    size_t n = 0;
    for(size_t i = 0; i < W; ++i) {
      if(parked[i].load(std::memory_order_acquire)) {
        ++n;
      }
    }
    return n;
  };

  auto global_deadline = clock::now() + std::chrono::seconds(22);

  for(int round = 1; round <= MAX_ROUNDS && clock::now() < global_deadline; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    // Start each round from a saturated sleeping population.  The short settle
    // delay makes it likely that threads which have marked themselves parked
    // have actually reached atomic_wait or are immediately about to do so.
    auto settle_deadline = clock::now() + std::chrono::seconds(2);
    while(count_parked() < W) {
      if(clock::now() > settle_deadline) {
        fail("workers did not all enter the wait protocol");
      }
      std::this_thread::yield();
    }

    std::this_thread::sleep_for(std::chrono::microseconds(300));

    const auto before = completed_waits.load(std::memory_order_acquire);

    notifier_done.store(0, std::memory_order_release);
    phase.fetch_add(1, std::memory_order_acq_rel);

    auto driver_deadline = clock::now() + std::chrono::milliseconds(200);
    while(notifier_done.load(std::memory_order_acquire) < P) {
      if(clock::now() > driver_deadline) {
        fail("notifier driver threads did not finish their burst");
      }
      std::this_thread::yield();
    }

    // With W parked waiters and EXPECTED <= W notify_one calls, a correct
    // implementation must let at least EXPECTED commit_wait calls return.
    // Over-waking is fine; under-waking indicates an effective lost wakeup.
    auto wake_deadline = clock::now() + std::chrono::milliseconds(200);
    while(completed_waits.load(std::memory_order_acquire) - before <
          static_cast<unsigned long long>(EXPECTED)) {
      if(clock::now() > wake_deadline) {
        fail("notify_one lost a wakeup: fewer waiters returned than notifications issued");
      }
      std::this_thread::yield();
    }
  }

  stop_notifiers.store(true, std::memory_order_release);
  phase.fetch_add(1, std::memory_order_acq_rel);

  for(auto& t : notifiers) {
    t.join();
  }

  stop_workers.store(true, std::memory_order_release);
  notifier->notify_all();

  for(auto& t : workers) {
    t.join();
  }

  return 0;
}

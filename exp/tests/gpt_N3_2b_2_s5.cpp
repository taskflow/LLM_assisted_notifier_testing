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

struct alignas(64) Slot {
  std::atomic<int> pred {0};
  std::atomic<int> done {0};
  tf::NonblockingNotifier* notifier {nullptr};
};

static inline void burn(unsigned n) {
  for(unsigned i=0; i<n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

static inline void wait_until_at_least(
  const std::atomic<int>& x,
  int v,
  const std::atomic<bool>& stop
) {
  unsigned spins = 0;
  while(x.load(std::memory_order_acquire) < v) {
    if(stop.load(std::memory_order_relaxed)) {
      return;
    }
    if((++spins & 1023u) == 0) {
      std::this_thread::yield();
    }
    else {
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }
  }
}

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  // Independent pairs: enough concurrency to get many races per round, but
  // capped so slow machines are not overwhelmed.
  size_t pairs = static_cast<size_t>(hc) * 2u;
  if(pairs < 8u) {
    pairs = 8u;
  }
  if(pairs > 64u) {
    pairs = 64u;
  }

  const int MAX_ROUNDS = 200000;

  std::vector<tf::NonblockingNotifier*> notifiers;
  notifiers.reserve(pairs);
  for(size_t i=0; i<pairs; ++i) {
    notifiers.push_back(new tf::NonblockingNotifier(1));
  }

  std::vector<Slot> slots(pairs);
  for(size_t i=0; i<pairs; ++i) {
    slots[i].notifier = notifiers[i];
  }

  std::atomic<int> phase {0};
  std::atomic<int> gate {0};
  std::atomic<int> arrived {0};
  std::atomic<int> completed {0};
  std::atomic<int> notified {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> threads;
  threads.reserve(pairs * 2u);

  for(size_t i=0; i<pairs; ++i) {
    threads.emplace_back([&, i] {
      for(int r=1; r<=MAX_ROUNDS; ++r) {

        wait_until_at_least(phase, r, stop);
        if(stop.load(std::memory_order_relaxed)) {
          return;
        }

        Slot& s = slots[i];

        // The main thread reset pred before publishing this phase.
        if(s.pred.load(std::memory_order_relaxed) != 0) {
          fail("predicate was not reset at start of round");
        }

        // Tell main that this waiter has performed the initial failed check
        // and is now poised immediately before prepare_wait.
        arrived.fetch_add(1, std::memory_order_acq_rel);

        wait_until_at_least(gate, r, stop);
        if(stop.load(std::memory_order_relaxed)) {
          return;
        }

        // Per-pair/per-round jitter sweeps both notify-before-prepare and
        // prepare-before-notify interleavings.
        unsigned j =
          static_cast<unsigned>(
            ((i + 1u) * 2654435761u + static_cast<unsigned>(r) * 1013904223u) >> 25
          );

        if(((static_cast<unsigned>(i) + static_cast<unsigned>(r)) & 15u) == 0u) {
          std::this_thread::yield();
        }
        burn(j);

        s.notifier->prepare_wait(0);

        if(((static_cast<unsigned>(i) ^ static_cast<unsigned>(r)) & 7u) == 0u) {
          burn(64);
        }

        if(s.pred.load(std::memory_order_relaxed) != 0) {
          s.notifier->cancel_wait(0);
        }
        else {
          s.notifier->commit_wait(0);
        }

        s.done.store(1, std::memory_order_release);
        completed.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  for(size_t i=0; i<pairs; ++i) {
    threads.emplace_back([&, i] {
      for(int r=1; r<=MAX_ROUNDS; ++r) {

        wait_until_at_least(phase, r, stop);
        if(stop.load(std::memory_order_relaxed)) {
          return;
        }

        wait_until_at_least(gate, r, stop);
        if(stop.load(std::memory_order_relaxed)) {
          return;
        }

        unsigned j =
          static_cast<unsigned>(
            ((i + 3u) * 2246822519u + static_cast<unsigned>(r) * 3266489917u) >> 26
          );

        if(((static_cast<unsigned>(i) * 3u + static_cast<unsigned>(r)) & 15u) == 0u) {
          std::this_thread::yield();
        }
        burn(j);

        slots[i].pred.store(1, std::memory_order_relaxed);
        slots[i].notifier->notify_one();
        notified.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto global_deadline =
    std::chrono::steady_clock::now() + std::chrono::seconds(22);

  for(int r=1; r<=MAX_ROUNDS; ++r) {

    if(std::chrono::steady_clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    arrived.store(0, std::memory_order_relaxed);
    completed.store(0, std::memory_order_relaxed);
    notified.store(0, std::memory_order_relaxed);

    for(size_t i=0; i<pairs; ++i) {
      slots[i].pred.store(0, std::memory_order_relaxed);
      slots[i].done.store(0, std::memory_order_relaxed);
    }

    phase.store(r, std::memory_order_release);

    auto arrive_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);

    while(arrived.load(std::memory_order_acquire) < static_cast<int>(pairs)) {
      if(std::chrono::steady_clock::now() >= global_deadline) {
        stop.store(true, std::memory_order_relaxed);
        phase.store(MAX_ROUNDS + 1, std::memory_order_release);
        gate.store(MAX_ROUNDS + 1, std::memory_order_release);
        for(auto& t : threads) {
          t.join();
        }
        for(auto* n : notifiers) {
          delete n;
        }
        return 0;
      }
      if(std::chrono::steady_clock::now() > arrive_deadline) {
        fail("worker did not reach pre-prepare barrier");
      }
      std::this_thread::yield();
    }

    // Let all waiters accumulate at the gate, then release both sides together.
    for(int k=0; k<4; ++k) {
      std::this_thread::yield();
    }

    gate.store(r, std::memory_order_release);

    auto round_deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);

    while(
      completed.load(std::memory_order_acquire) < static_cast<int>(pairs) ||
      notified.load(std::memory_order_acquire) < static_cast<int>(pairs)
    ) {
      if(std::chrono::steady_clock::now() > round_deadline) {
        if(notified.load(std::memory_order_acquire) == static_cast<int>(pairs)) {
          fail("lost wakeup: all notifications were sent but a waiter did not return");
        }
        fail("round timed out before all notifier threads ran");
      }
      std::this_thread::yield();
    }

    for(size_t i=0; i<pairs; ++i) {
      if(slots[i].done.load(std::memory_order_acquire) != 1) {
        fail("completed count disagreed with waiter done flag");
      }
    }
  }

  stop.store(true, std::memory_order_relaxed);
  phase.store(MAX_ROUNDS + 1, std::memory_order_release);
  gate.store(MAX_ROUNDS + 1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  for(auto* n : notifiers) {
    delete n;
  }

  return 0;
}

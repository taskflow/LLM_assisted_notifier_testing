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

using Clock = std::chrono::steady_clock;

// The old test forced this order:
//
//   prepare_wait by all waiters
//   commit_wait by all waiters
//   notify_all
//
// That avoids the lost-wakeup window.  This test instead races the intended
// protocol:
//
//   waiter:   if (!pred) prepare_wait(); if (!pred) commit_wait(); else cancel;
//   notifier: pred = true; notify_all();
//
// A correct implementation's fences prevent both sides from missing each other:
// either the waiter sees pred == true after prepare_wait and cancels, or the
// notifier sees the waiter count and advances the epoch.  If both miss, the
// waiter sleeps even though pred is true and notify_all has already returned.

constexpr int PAIRS = 64;
constexpr int MAX_ROUNDS = 200000;

struct alignas(128) Slot {
  explicit Slot(int i) : notifier(1), id(i) {}

  tf::AtomicNotifier notifier;
  std::atomic<int> predicate {0};
  std::atomic<int> waiter_done {0};
  std::atomic<int> notifier_done {0};
  int id;
};

unsigned mix(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

void tiny_pause(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if((i & 63u) == 63u) {
      std::this_thread::yield();
    }
  }
}

bool all_done(const std::vector<Slot*>& slots, int round) {
  for(auto* s : slots) {
    if(s->waiter_done.load(std::memory_order_acquire) < round) {
      return false;
    }
    if(s->notifier_done.load(std::memory_order_acquire) < round) {
      return false;
    }
  }
  return true;
}

void wait_for_round_or_fail(
  const std::vector<Slot*>& slots,
  int round,
  Clock::time_point deadline
) {
  unsigned spins = 0;

  while(Clock::now() < deadline) {
    if(all_done(slots, round)) {
      return;
    }

    if((++spins & 255u) == 0u) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }

  for(auto* s : slots) {
    const int wd = s->waiter_done.load(std::memory_order_acquire);
    const int nd = s->notifier_done.load(std::memory_order_acquire);
    const int pred = s->predicate.load(std::memory_order_relaxed);
    const size_t waiters = s->notifier.num_waiters();

    if(wd < round && nd >= round && pred == 1 && waiters != 0) {
      fail("lost wake: waiter remained asleep after predicate=true and notify_all returned");
    }
  }

  for(auto* s : slots) {
    if(s->notifier_done.load(std::memory_order_acquire) < round) {
      fail("timeout waiting for notifier thread");
    }
  }

  fail("timeout waiting for waiter thread");
}

}  // namespace

int main() {
  std::vector<Slot*> slots;
  slots.reserve(PAIRS);

  for(int i = 0; i < PAIRS; ++i) {
    slots.push_back(new Slot(i));
  }

  std::atomic<int> current_round {0};

  std::vector<std::thread> threads;
  threads.reserve(PAIRS * 2);

  for(auto* s : slots) {
    threads.emplace_back([&, s] {
      int last_round = 0;

      for(;;) {
        int r = current_round.load(std::memory_order_acquire);
        while(r == last_round) {
          current_round.wait(r, std::memory_order_relaxed);
          r = current_round.load(std::memory_order_acquire);
        }

        if(r < 0) {
          return;
        }

        last_round = r;

        const unsigned h = mix(static_cast<unsigned>(r) * 1315423911u
                             + static_cast<unsigned>(s->id) * 2654435761u);

        tiny_pause(h & 31u);

        if(s->predicate.load(std::memory_order_relaxed) == 0) {
          s->notifier.prepare_wait(0);

          // Deliberately widen the vulnerable window between prepare_wait and
          // the predicate recheck.  Correct code still cannot lose the wake.
          tiny_pause((h >> 5) & 255u);

          if(s->predicate.load(std::memory_order_relaxed) == 0) {
            s->notifier.commit_wait(0);
          }
          else {
            s->notifier.cancel_wait(0);
          }
        }

        s->waiter_done.store(r, std::memory_order_release);
        s->waiter_done.notify_one();
      }
    });

    threads.emplace_back([&, s] {
      int last_round = 0;

      for(;;) {
        int r = current_round.load(std::memory_order_acquire);
        while(r == last_round) {
          current_round.wait(r, std::memory_order_relaxed);
          r = current_round.load(std::memory_order_acquire);
        }

        if(r < 0) {
          return;
        }

        last_round = r;

        const unsigned h = mix(static_cast<unsigned>(r) * 2246822519u
                             + static_cast<unsigned>(s->id) * 3266489917u);

        // Vary whether the notifier tends to run before, during, or after the
        // waiter's prepare/recheck window.
        tiny_pause((h >> 3) & 255u);

        s->predicate.store(1, std::memory_order_relaxed);
        s->notifier.notify_all();

        s->notifier_done.store(r, std::memory_order_release);
        s->notifier_done.notify_one();
      }
    });
  }

  const auto global_deadline = Clock::now() + std::chrono::seconds(23);
  int completed_rounds = 0;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(Clock::now() + std::chrono::seconds(3) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(auto* s : slots) {
      if(s->notifier.num_waiters() != 0) {
        fail("waiter count nonzero before starting round");
      }
      s->predicate.store(0, std::memory_order_relaxed);
    }

    current_round.store(round, std::memory_order_release);
    current_round.notify_all();

    wait_for_round_or_fail(
      slots,
      round,
      Clock::now() + std::chrono::seconds(3)
    );

    for(auto* s : slots) {
      if(s->notifier.num_waiters() != 0) {
        fail("waiter count nonzero after completed round");
      }
      if(s->predicate.load(std::memory_order_relaxed) != 1) {
        fail("predicate was not set by notifier");
      }
    }

    completed_rounds = round;
  }

  current_round.store(-1, std::memory_order_release);
  current_round.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(completed_rounds == 0) {
    fail("no stress rounds completed");
  }

  for(auto* s : slots) {
    if(s->notifier.num_waiters() != 0) {
      fail("waiter count nonzero at end of test");
    }
  }

  for(auto* s : slots) {
    delete s;
  }

  return 0;
}

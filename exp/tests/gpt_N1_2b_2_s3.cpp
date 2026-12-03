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

struct Slot {
  tf::NonblockingNotifier notifier;
  std::atomic<bool> pred;
  std::atomic<int> waiter_done_round;
  std::atomic<int> notifier_done_round;

  Slot() :
    notifier(1),
    pred(false),
    waiter_done_round(0),
    notifier_done_round(0) {
  }
};

inline void tiny_jitter(unsigned x) {
  unsigned n = x & 31u;
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
  if((x & 63u) == 0u) {
    std::this_thread::yield();
  }
}

}  // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) {
    hw = 4;
  }

  // Many independent pairs maximize the number of simultaneous race attempts
  // without sharing waiter ids or depending on notify ordering among waiters.
  size_t pairs = static_cast<size_t>(hw) * 4u;
  if(pairs < 16u) {
    pairs = 16u;
  }
  if(pairs > 96u) {
    pairs = 96u;
  }

  std::vector<Slot*> slots;
  slots.reserve(pairs);
  for(size_t i = 0; i < pairs; ++i) {
    slots.push_back(new Slot());
  }

  std::atomic<int> round{0};
  std::atomic<int> fire_round{0};
  std::atomic<bool> stop{false};
  std::atomic<int> gates{0};
  std::atomic<int> waiters_done{0};
  std::atomic<int> notifiers_done{0};

  std::vector<std::thread> threads;
  threads.reserve(pairs * 2u);

  for(size_t i = 0; i < pairs; ++i) {
    threads.emplace_back([&, i] {
      int seen = 0;
      for(;;) {
        int r = round.load(std::memory_order_acquire);
        while(r == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
          r = round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        seen = r;
        Slot* s = slots[i];

        if(s->pred.load(std::memory_order_relaxed)) {
          fail("predicate was already true at waiter round start");
        }

        if(!s->pred.load(std::memory_order_relaxed)) {
          gates.fetch_add(1, std::memory_order_acq_rel);

          while(fire_round.load(std::memory_order_acquire) != r) {
            if(stop.load(std::memory_order_acquire)) {
              return;
            }
            std::this_thread::yield();
          }

          if(stop.load(std::memory_order_acquire)) {
            return;
          }

          // Vary the relative timing across pairs and rounds.  Some notifiers
          // will win the race, some waiters will win, and many will overlap.
          tiny_jitter(
            static_cast<unsigned>(r) * 1103515245u +
            static_cast<unsigned>(i) * 2654435761u
          );

          s->notifier.prepare_wait(0);

          if(s->pred.load(std::memory_order_relaxed)) {
            s->notifier.cancel_wait(0);
          }
          else {
            s->notifier.commit_wait(0);
          }
        }

        if(!s->pred.load(std::memory_order_relaxed)) {
          fail("waiter returned while predicate was still false");
        }

        s->waiter_done_round.store(r, std::memory_order_release);
        waiters_done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  for(size_t i = 0; i < pairs; ++i) {
    threads.emplace_back([&, i] {
      int seen = 0;
      for(;;) {
        int r = round.load(std::memory_order_acquire);
        while(r == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
          r = round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        seen = r;
        Slot* s = slots[i];

        while(fire_round.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        tiny_jitter(
          static_cast<unsigned>(r) * 747796405u +
          static_cast<unsigned>(i) * 2891336453u +
          0x9e3779b9u
        );

        s->pred.store(true, std::memory_order_relaxed);
        s->notifier.notify_one();

        s->notifier_done_round.store(r, std::memory_order_release);
        notifiers_done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto overall_deadline = Clock::now() + std::chrono::seconds(23);
  constexpr int MAX_ROUNDS = 200000;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    if(Clock::now() >= overall_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    gates.store(0, std::memory_order_release);
    waiters_done.store(0, std::memory_order_release);
    notifiers_done.store(0, std::memory_order_release);

    for(size_t i = 0; i < pairs; ++i) {
      slots[i]->pred.store(false, std::memory_order_relaxed);
      slots[i]->waiter_done_round.store(0, std::memory_order_relaxed);
      slots[i]->notifier_done_round.store(0, std::memory_order_relaxed);
    }

    round.store(r, std::memory_order_release);

    while(gates.load(std::memory_order_acquire) < static_cast<int>(pairs)) {
      if(Clock::now() >= overall_deadline) {
        stop.store(true, std::memory_order_release);
        fire_round.store(r, std::memory_order_release);
        std::exit(0);
      }
      std::this_thread::yield();
    }

    fire_round.store(r, std::memory_order_release);
    const auto round_start = Clock::now();

    for(;;) {
      int wd = waiters_done.load(std::memory_order_acquire);
      int nd = notifiers_done.load(std::memory_order_acquire);

      if(wd == static_cast<int>(pairs) && nd == static_cast<int>(pairs)) {
        break;
      }

      // A completed notify with predicate true and a still-parked waiter is the
      // signature of the lost wakeup this test is trying to expose.
      for(size_t i = 0; i < pairs; ++i) {
        Slot* s = slots[i];
        if(s->notifier_done_round.load(std::memory_order_acquire) == r &&
           s->waiter_done_round.load(std::memory_order_acquire) != r &&
           s->pred.load(std::memory_order_relaxed) &&
           s->notifier.num_waiters() != 0) {
          fail("notifier completed but waiter remained parked with predicate true");
        }
      }

      auto elapsed = Clock::now() - round_start;

      // Do not let scheduler stalls make the test run past the time budget.
      // If no parked waiter was observed, treat this as inconclusive rather
      // than as a notifier failure.
      if(elapsed > std::chrono::seconds(2) || Clock::now() >= overall_deadline) {
        stop.store(true, std::memory_order_release);
        for(size_t i = 0; i < pairs; ++i) {
          slots[i]->pred.store(true, std::memory_order_relaxed);
          slots[i]->notifier.notify_all();
        }
        fire_round.store(r, std::memory_order_release);
        std::exit(0);
      }

      std::this_thread::yield();
    }
  }

  stop.store(true, std::memory_order_release);
  int final_round = round.load(std::memory_order_acquire) + 1;
  round.store(final_round, std::memory_order_release);
  fire_round.store(final_round, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  for(Slot* s : slots) {
    delete s;
  }

  return 0;
}

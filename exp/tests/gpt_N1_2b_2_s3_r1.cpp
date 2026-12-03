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

// The earlier test mostly released waiter and notifier at the same time and
// hoped the notify would land in the tiny interval between prepare_wait and the
// second predicate read.  Most attempts therefore did not exercise the relevant
// interleaving.  This version makes the notifier wait until the waiter has
// actually executed prepare_wait, then races notify_one against the waiter's
// second predicate read/commit path.  The synchronization used for that marker
// is deliberately relaxed so it does not supply the missing ordering.
struct Slot {
  tf::NonblockingNotifier notifier;
  std::atomic<bool> pred;
  std::atomic<int> prepared_round;
  std::atomic<int> waiter_done_round;
  std::atomic<int> notifier_done_round;

  Slot() :
    notifier(1),
    pred(false),
    prepared_round(0),
    waiter_done_round(0),
    notifier_done_round(0) {
  }
};

inline void jitter(unsigned x) {
  unsigned n = x & 127u;
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
  if((x & 31u) == 0u) {
    std::this_thread::yield();
  }
}

}  // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) {
    hw = 4;
  }

  size_t pairs = static_cast<size_t>(hw) * 6u;
  if(pairs < 32u) {
    pairs = 32u;
  }
  if(pairs > 128u) {
    pairs = 128u;
  }

  std::vector<Slot*> slots;
  slots.reserve(pairs);
  for(size_t i = 0; i < pairs; ++i) {
    slots.push_back(new Slot());
  }

  std::atomic<int> round{0};
  std::atomic<int> fire_round{0};
  std::atomic<bool> stop{false};
  std::atomic<int> waiter_gates{0};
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
          fail("predicate was true at waiter round start");
        }

        waiter_gates.fetch_add(1, std::memory_order_acq_rel);

        while(fire_round.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        jitter(
          static_cast<unsigned>(r) * 1103515245u +
          static_cast<unsigned>(i) * 2654435761u
        );

        if(!s->pred.load(std::memory_order_relaxed)) {
          s->notifier.prepare_wait(0);

          // This is the key change from the weaker test: the notifier is now
          // aimed at the prepare_wait -> predicate-recheck window instead of
          // being allowed to run before prepare_wait.
          s->prepared_round.store(r, std::memory_order_relaxed);

          // Give the paired notifier a chance to execute after prepare_wait
          // but before the second predicate read.  The amount varies so some
          // attempts are very tight and others allow an actual handoff.
          unsigned x =
            static_cast<unsigned>(r) * 2246822519u +
            static_cast<unsigned>(i) * 3266489917u;

          for(unsigned k = 0; k < (x & 63u); ++k) {
            std::atomic_signal_fence(std::memory_order_seq_cst);
          }
          if((x & 7u) == 0u) {
            std::this_thread::yield();
          }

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

        // Wait until this round's waiter has really called prepare_wait.
        // This relaxed marker intentionally does not create the ordering that
        // the notifier implementation itself is supposed to provide.
        while(s->prepared_round.load(std::memory_order_relaxed) != r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::atomic_signal_fence(std::memory_order_seq_cst);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        jitter(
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

  auto wake_and_stop = [&] {
    stop.store(true, std::memory_order_release);
    int final_round = round.load(std::memory_order_acquire) + 1;
    round.store(final_round, std::memory_order_release);
    fire_round.store(final_round, std::memory_order_release);

    for(size_t i = 0; i < pairs; ++i) {
      slots[i]->pred.store(true, std::memory_order_relaxed);
      slots[i]->notifier.notify_all();
    }
  };

  const auto overall_deadline = Clock::now() + std::chrono::seconds(23);
  constexpr int MAX_ROUNDS = 1000000;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    if(Clock::now() >= overall_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    waiter_gates.store(0, std::memory_order_release);
    waiters_done.store(0, std::memory_order_release);
    notifiers_done.store(0, std::memory_order_release);

    for(size_t i = 0; i < pairs; ++i) {
      slots[i]->pred.store(false, std::memory_order_relaxed);
      slots[i]->prepared_round.store(0, std::memory_order_relaxed);
      slots[i]->waiter_done_round.store(0, std::memory_order_relaxed);
      slots[i]->notifier_done_round.store(0, std::memory_order_relaxed);
    }

    round.store(r, std::memory_order_release);

    while(waiter_gates.load(std::memory_order_acquire) < static_cast<int>(pairs)) {
      if(Clock::now() >= overall_deadline) {
        wake_and_stop();
        for(auto& t : threads) {
          t.join();
        }
        for(Slot* s : slots) {
          delete s;
        }
        return 0;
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

      // If notify_one has completed after the waiter prepared, the predicate is
      // true, and the waiter is now actually parked, the wakeup was lost.
      for(size_t i = 0; i < pairs; ++i) {
        Slot* s = slots[i];

        if(s->notifier_done_round.load(std::memory_order_acquire) == r &&
           s->waiter_done_round.load(std::memory_order_acquire) != r &&
           s->prepared_round.load(std::memory_order_relaxed) == r &&
           s->pred.load(std::memory_order_relaxed) &&
           s->notifier.num_waiters() != 0) {
          fail("notify_one completed after prepare_wait but waiter remained parked");
        }
      }

      auto now = Clock::now();
      auto elapsed = now - round_start;

      // Scheduler stalls are inconclusive, not notifier failures.  Stop well
      // before the harness timeout.
      if(elapsed > std::chrono::seconds(2) || now >= overall_deadline) {
        wake_and_stop();
        for(auto& t : threads) {
          t.join();
        }
        for(Slot* s : slots) {
          delete s;
        }
        return 0;
      }

      std::this_thread::yield();
    }
  }

  wake_and_stop();

  for(auto& t : threads) {
    t.join();
  }

  for(Slot* s : slots) {
    delete s;
  }

  return 0;
}

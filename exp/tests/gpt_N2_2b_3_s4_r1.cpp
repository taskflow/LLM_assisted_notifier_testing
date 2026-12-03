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

using clock_type = std::chrono::steady_clock;

struct Slot {
  tf::NonblockingNotifier notifier;
  std::atomic<int> predicate;
  std::atomic<int> ready;
  std::atomic<int> notified;
  std::atomic<int> done;

  Slot() :
    notifier(1),
    predicate(0),
    ready(0),
    notified(0),
    done(0) {
  }
};

inline void burn(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

bool wait_until_at_least(
  std::atomic<int>& value,
  int target,
  clock_type::time_point deadline
) {
  while(value.load(std::memory_order_acquire) < target) {
    if(clock_type::now() > deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

}  // namespace

int main() {
  constexpr int ROUNDS = 8000;

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 8;
  }

  // Many independent one-waiter notifiers increase the number of attempts per
  // printed round without making the notifier state machine depend on multiple
  // waiter IDs in the same object.
  unsigned PAIRS = hc;
  if(PAIRS < 4) {
    PAIRS = 4;
  }
  if(PAIRS > 32) {
    PAIRS = 32;
  }

  std::vector<Slot*> slots;
  slots.reserve(PAIRS);
  for(unsigned i = 0; i < PAIRS; ++i) {
    slots.push_back(new Slot());
  }

  std::atomic<int> start_round{0};
  std::atomic<int> fire_round{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> waiters;
  std::vector<std::thread> notifiers;
  waiters.reserve(PAIRS);
  notifiers.reserve(PAIRS);

  for(unsigned i = 0; i < PAIRS; ++i) {
    Slot* s = slots[i];

    waiters.emplace_back([&, s, i] {
      for(int r = 1; r <= ROUNDS; ++r) {
        while(start_round.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        // Initial predicate check.  The notifier for this round is not allowed
        // to run until after this point.
        if(s->predicate.load(std::memory_order_acquire) >= r) {
          fail("predicate became true before the waiter entered the race");
        }

        // Signal that this waiter is poised immediately before prepare_wait.
        // Unlike the old test, the notifier is not waiting for prepare_wait to
        // complete; both sides will be released together by fire_round.
        s->ready.store(r, std::memory_order_release);

        while(fire_round.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        // Deterministic small skew so different pairs hit different parts of
        // the prepare/notify/recheck race window.
        burn(((static_cast<unsigned>(r) * 13u) + i * 7u) & 63u);

        s->notifier.prepare_wait(0);

        if(s->predicate.load(std::memory_order_acquire) < r) {
          s->notifier.commit_wait(0);
        }
        else {
          s->notifier.cancel_wait(0);
        }

        if(s->predicate.load(std::memory_order_acquire) < r) {
          fail("waiter returned before the notifying predicate became true");
        }

        s->done.store(r, std::memory_order_release);
      }
    });

    notifiers.emplace_back([&, s, i] {
      for(int r = 1; r <= ROUNDS; ++r) {
        while(start_round.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        while(s->ready.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        while(fire_round.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        burn(((static_cast<unsigned>(r) * 17u) + i * 5u + 11u) & 63u);

        // The intended protocol: publish the predicate first, then notify.
        s->predicate.store(r, std::memory_order_release);
        s->notifier.notify_one();
        s->notified.store(r, std::memory_order_release);
      }
    });
  }

  const auto global_deadline = clock_type::now() + std::chrono::seconds(23);

  for(int r = 1; r <= ROUNDS; ++r) {
    if(clock_type::now() > global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    start_round.store(r, std::memory_order_release);

    auto ready_deadline = clock_type::now() + std::chrono::seconds(3);
    for(unsigned i = 0; i < PAIRS; ++i) {
      if(!wait_until_at_least(slots[i]->ready, r, ready_deadline)) {
        fail("waiter did not reach the pre-prepare race point");
      }
    }

    // Release all waiter/notifier pairs together.  This is the actual race:
    // waiter calls prepare_wait and rechecks the predicate while notifier stores
    // the predicate and calls notify_one.
    fire_round.store(r, std::memory_order_release);

    auto done_deadline = clock_type::now() + std::chrono::seconds(3);
    for(unsigned i = 0; i < PAIRS; ++i) {
      if(!wait_until_at_least(slots[i]->done, r, done_deadline)) {
        if(slots[i]->notified.load(std::memory_order_acquire) >= r) {
          if(slots[i]->notifier.num_waiters() != 0) {
            fail("lost wake: waiter parked after notify raced with prepare_wait");
          }
          fail("waiter did not complete after notify raced with prepare_wait");
        }
        fail("notifier thread did not run in time");
      }
    }

    for(unsigned i = 0; i < PAIRS; ++i) {
      if(slots[i]->notifier.num_waiters() != 0) {
        fail("notifier reports a committed waiter after the round completed");
      }
    }
  }

  stop.store(true, std::memory_order_release);
  start_round.store(ROUNDS + 1, std::memory_order_release);
  fire_round.store(ROUNDS + 1, std::memory_order_release);

  for(auto& t : waiters) {
    t.join();
  }
  for(auto& t : notifiers) {
    t.join();
  }

  for(Slot* s : slots) {
    delete s;
  }

  return 0;
}

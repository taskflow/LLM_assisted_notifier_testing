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

#include <memory>

namespace {

constexpr int MAX_ROUNDS = 200000;

inline void burn(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

inline void polite_spin(unsigned& spins) {
  if((++spins & 0x3ffu) == 0u) {
    std::this_thread::yield();
  }
  else {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

struct Slot {
  tf::NonblockingNotifier notifier;
  std::atomic<int> predicate;

  Slot() : notifier(1), predicate(0) {
  }
};

}  // namespace

int main() {

  const unsigned hc0 = std::thread::hardware_concurrency();
  const unsigned hc = hc0 ? hc0 : 8u;

  // The previous test used one shared notifier and one notifying thread.  That
  // lets unrelated waiters mask the interesting empty/non-empty transition and
  // gives relatively few truly head-to-head races.  Use many independent
  // one-waiter notifiers instead: each slot is a direct Dekker-style race
  // between exactly one prepare_wait/recheck and exactly one predicate/notify.
  size_t slots_n = static_cast<size_t>(hc) * 4u;
  if(slots_n < 8u) {
    slots_n = 8u;
  }
  if(slots_n > 64u) {
    slots_n = 64u;
  }

  std::vector<std::unique_ptr<Slot>> slots;
  slots.reserve(slots_n);
  for(size_t i = 0; i < slots_n; ++i) {
    slots.emplace_back(std::make_unique<Slot>());
  }

  std::atomic<int> phase {0};
  std::atomic<int> go {0};
  std::atomic<unsigned> ready {0};
  std::atomic<unsigned> waiter_done {0};
  std::atomic<unsigned> notifier_done {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> threads;
  threads.reserve(slots_n * 2u);

  for(size_t id = 0; id < slots_n; ++id) {

    threads.emplace_back([&, id] {
      Slot& s = *slots[id];

      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        unsigned spins = 0;
        while(!stop.load(std::memory_order_relaxed) &&
              phase.load(std::memory_order_acquire) < r) {
          polite_spin(spins);
        }
        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        // Sample the old value immediately before the start gate.  The notifier
        // for this slot is not allowed to publish round r until after all
        // parties have reached this gate, so this should be false.  Keeping the
        // old predicate value hot in the waiter's cache also makes stale relaxed
        // rechecks more likely on weakly ordered machines.
        for(unsigned k = 0; k < 4; ++k) {
          if(s.predicate.load(std::memory_order_relaxed) >= r) {
            fail("predicate advanced before the round was released");
          }
          burn(1);
        }

        ready.fetch_add(1, std::memory_order_release);

        spins = 0;
        while(!stop.load(std::memory_order_relaxed) &&
              go.load(std::memory_order_acquire) < r) {
          polite_spin(spins);
        }
        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        // Sweep the relative position of prepare_wait against the slot's
        // notifier.  There is intentionally no burn after prepare_wait: delaying
        // the predicate recheck gives the notifying store more time to become
        // visible and masks the missing prepare-side ordering.
        const unsigned wdelay =
          32u + static_cast<unsigned>((id * 17u + static_cast<size_t>(r) * 5u) & 63u);
        burn(wdelay);

        s.notifier.prepare_wait(0);

        if(stop.load(std::memory_order_relaxed) ||
           s.predicate.load(std::memory_order_relaxed) >= r) {
          s.notifier.cancel_wait(0);
        }
        else {
          s.notifier.commit_wait(0);
        }

        waiter_done.fetch_add(1, std::memory_order_release);
      }
    });

    threads.emplace_back([&, id] {
      Slot& s = *slots[id];

      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        unsigned spins = 0;
        while(!stop.load(std::memory_order_relaxed) &&
              phase.load(std::memory_order_acquire) < r) {
          polite_spin(spins);
        }
        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        ready.fetch_add(1, std::memory_order_release);

        spins = 0;
        while(!stop.load(std::memory_order_relaxed) &&
              go.load(std::memory_order_acquire) < r) {
          polite_spin(spins);
        }
        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        // Sweep notifications across, before, and just after the waiter's
        // prepare_wait.  Different slots use different offsets in the same
        // printed round, multiplying the number of near misses per round.
        const unsigned slot =
          static_cast<unsigned>((static_cast<size_t>(r) * 13u + id * 29u) % 48u);

        if(slot < 40u) {
          burn(slot * 4u);
        }
        else if(slot < 44u) {
          burn(160u + (slot - 40u) * 32u);
        }
        else if(slot == 44u) {
          std::this_thread::yield();
        }
        else {
          burn(8u + (slot - 45u) * 16u);
        }

        s.predicate.store(r, std::memory_order_relaxed);
        s.notifier.notify_all();

        notifier_done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto overall_deadline =
    std::chrono::steady_clock::now() + std::chrono::seconds(22);

  for(int r = 1; r <= MAX_ROUNDS &&
                std::chrono::steady_clock::now() < overall_deadline; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    ready.store(0, std::memory_order_release);
    waiter_done.store(0, std::memory_order_release);
    notifier_done.store(0, std::memory_order_release);

    phase.store(r, std::memory_order_release);

    unsigned spins = 0;
    while(ready.load(std::memory_order_acquire) < slots_n * 2u) {
      if(std::chrono::steady_clock::now() >= overall_deadline) {
        stop.store(true, std::memory_order_relaxed);
        phase.store(MAX_ROUNDS + 1, std::memory_order_release);
        go.store(MAX_ROUNDS + 1, std::memory_order_release);
        for(auto& s : slots) {
          s->predicate.store(MAX_ROUNDS + 1, std::memory_order_relaxed);
          s->notifier.notify_all();
        }
        for(auto& t : threads) {
          t.join();
        }
        return 0;
      }
      polite_spin(spins);
    }

    go.store(r, std::memory_order_release);

    bool all_notifiers_seen = false;
    auto all_notifiers_time = std::chrono::steady_clock::time_point{};

    spins = 0;
    while(waiter_done.load(std::memory_order_acquire) < slots_n ||
          notifier_done.load(std::memory_order_acquire) < slots_n) {

      const auto now = std::chrono::steady_clock::now();

      if(notifier_done.load(std::memory_order_acquire) == slots_n &&
         waiter_done.load(std::memory_order_acquire) < slots_n) {

        if(!all_notifiers_seen) {
          all_notifiers_seen = true;
          all_notifiers_time = now;
        }

        // Once every notify_all has returned, a correct implementation should
        // not leave any waiter parked.  Allow a scheduling grace period so a
        // woken but not-yet-scheduled thread does not look like a lost wakeup.
        if(now - all_notifiers_time > std::chrono::milliseconds(2500)) {
          size_t committed = 0;
          for(auto& s : slots) {
            committed += s->notifier.num_waiters();
          }

          std::fprintf(
            stderr,
            "round %d: waiters_done=%u of %zu, notifiers_done=%u of %zu, committed_waiters=%zu\n",
            r,
            waiter_done.load(std::memory_order_relaxed),
            slots_n,
            notifier_done.load(std::memory_order_relaxed),
            slots_n,
            committed
          );
          fail("lost wakeup: all notify_all calls returned but a waiter remained asleep");
        }
      }

      if(now >= overall_deadline) {
        break;
      }

      polite_spin(spins);
    }
  }

  stop.store(true, std::memory_order_relaxed);
  phase.store(MAX_ROUNDS + 1, std::memory_order_release);
  go.store(MAX_ROUNDS + 1, std::memory_order_release);

  for(auto& s : slots) {
    s->predicate.store(MAX_ROUNDS + 1, std::memory_order_relaxed);
    s->notifier.notify_all();
  }

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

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
#include <cstdint>

namespace {

struct Slot {
  tf::AtomicNotifier notifier;
  std::atomic<bool> predicate;
  std::atomic<int> done_round;
  std::atomic<int> notified_round;

  Slot() :
    notifier(1),
    predicate(false),
    done_round(0),
    notified_round(0) {
  }
};

inline void spin_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
  }
}

}  // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  // Enough pairs to multiply race attempts, but capped to avoid creating so
  // many runnable threads that scheduler latency alone looks like a failure.
  size_t pairs = static_cast<size_t>(hc) * 2;
  if(pairs < 4) {
    pairs = 4;
  }
  if(pairs > 16) {
    pairs = 16;
  }

  constexpr int MAX_ROUNDS = 20000;

  std::vector<std::unique_ptr<Slot>> slots;
  slots.reserve(pairs);
  for(size_t i = 0; i < pairs; ++i) {
    slots.emplace_back(std::make_unique<Slot>());
  }

  std::atomic<int> current_round {0};
  std::atomic<bool> stop {false};
  std::atomic<int> ready {0};

  std::vector<std::thread> threads;
  threads.reserve(pairs * 2);

  for(size_t i = 0; i < pairs; ++i) {
    Slot* s = slots[i].get();

    threads.emplace_back([&, s, i] {
      int seen = 0;
      ready.fetch_add(1, std::memory_order_release);

      for(;;) {
        int r;
        while((r = current_round.load(std::memory_order_acquire)) == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          spin_delay(64);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        seen = r;

        // Documented waiter-side protocol.
        if(!s->predicate.load(std::memory_order_relaxed)) {
          s->notifier.prepare_wait(0);

          // Widen the interval in which the notifier may run after this waiter
          // has executed prepare_wait but before the waiter has rechecked the
          // predicate and gone into atomic wait.  The variation prevents all
          // pairs from hitting the exact same timing every round.
          unsigned d = 32u + static_cast<unsigned>(((r * 17u) + (i * 53u)) & 127u);
          spin_delay(d);

          if(s->predicate.load(std::memory_order_relaxed)) {
            s->notifier.cancel_wait(0);
          }
          else {
            s->notifier.commit_wait(0);
          }
        }

        s->done_round.store(r, std::memory_order_release);
      }
    });

    threads.emplace_back([&, s, i] {
      int seen = 0;
      ready.fetch_add(1, std::memory_order_release);

      for(;;) {
        int r;
        while((r = current_round.load(std::memory_order_acquire)) == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          spin_delay(64);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        seen = r;

        // Delay the notifying side by a small, varying amount so that across
        // pairs and rounds it often lands near the waiter's prepare/recheck
        // window rather than always before or always after it.
        uint32_t x = static_cast<uint32_t>(r) * 1103515245u
                   + static_cast<uint32_t>(i) * 12345u
                   + 0x9e3779b9u;
        unsigned d = 8u + ((x >> 16) & 255u);
        spin_delay(d);

        // Documented notifier-side protocol.
        s->predicate.store(true, std::memory_order_relaxed);
        s->notifier.notify_all();

        s->notified_round.store(r, std::memory_order_release);
      }
    });
  }

  while(ready.load(std::memory_order_acquire) != static_cast<int>(pairs * 2)) {
    std::this_thread::yield();
  }

  const auto test_start = std::chrono::steady_clock::now();
  const auto test_limit = std::chrono::seconds(23);
  const auto suspect_grace = std::chrono::milliseconds(750);
  const auto round_limit = std::chrono::seconds(5);

  std::vector<std::chrono::steady_clock::time_point> suspect_since(pairs);

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(std::chrono::steady_clock::now() - test_start > test_limit) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    for(size_t i = 0; i < pairs; ++i) {
      slots[i]->predicate.store(false, std::memory_order_relaxed);
      slots[i]->done_round.store(r - 1, std::memory_order_release);
      slots[i]->notified_round.store(r - 1, std::memory_order_release);
      suspect_since[i] = {};
    }

    current_round.store(r, std::memory_order_release);

    const auto round_start = std::chrono::steady_clock::now();

    for(;;) {
      bool all_done = true;
      const auto now = std::chrono::steady_clock::now();

      for(size_t i = 0; i < pairs; ++i) {
        Slot* s = slots[i].get();

        if(s->done_round.load(std::memory_order_acquire) >= r) {
          suspect_since[i] = {};
          continue;
        }

        all_done = false;

        const bool notifier_finished =
          s->notified_round.load(std::memory_order_acquire) >= r;

        // If notify has completed, the predicate is true, and the notifier
        // still records a waiter for a sustained interval, the intended wakeup
        // was lost.  A correct implementation should have advanced the epoch,
        // allowing commit_wait either not to sleep or to return immediately.
        if(notifier_finished &&
           s->predicate.load(std::memory_order_relaxed) &&
           s->notifier.num_waiters() != 0) {

          if(suspect_since[i].time_since_epoch().count() == 0) {
            suspect_since[i] = now;
          }
          else if(now - suspect_since[i] > suspect_grace) {
            fail("lost wakeup: waiter remained registered after completed notification");
          }
        }
        else {
          suspect_since[i] = {};
        }
      }

      if(all_done) {
        break;
      }

      if(now - round_start > round_limit) {
        fail("round did not complete within bounded time");
      }

      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }

  stop.store(true, std::memory_order_release);
  current_round.fetch_add(1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

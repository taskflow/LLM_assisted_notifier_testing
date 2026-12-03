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

struct Slot {
  alignas(64) std::atomic<int> flag {0};
  alignas(64) std::atomic<int> checked {0};
  alignas(64) std::atomic<int> notified {0};
  alignas(64) std::atomic<int> done {0};

  tf::NonblockingNotifier notifier;

  Slot() : notifier(1) {}
};

inline void burn(unsigned n) {
  for(unsigned i=0; i<n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

inline unsigned mix(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

}  // namespace

int main() {

  using clock = std::chrono::steady_clock;

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 8;
  }

  // Many independent pairs give many chances per printed round while keeping
  // each notifier's expected behavior simple: one predicate, one waiter,
  // one notification.
  int pairs = static_cast<int>(hc);
  if(pairs < 2) {
    pairs = 2;
  }
  if(pairs > 32) {
    pairs = 32;
  }

  constexpr int MAX_ROUNDS = 20000;
  constexpr int STOP_PHASE = 0x3fffffff;

  std::fprintf(stderr, "CONFIG pairs=%d max_rounds=%d\n", pairs, MAX_ROUNDS);
  std::fflush(stderr);

  std::vector<Slot*> slots;
  slots.reserve(static_cast<size_t>(pairs));
  for(int i=0; i<pairs; ++i) {
    slots.push_back(new Slot());
  }

  std::atomic<int> phase {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> waiters;
  std::vector<std::thread> notifiers;
  waiters.reserve(static_cast<size_t>(pairs));
  notifiers.reserve(static_cast<size_t>(pairs));

  for(int id=0; id<pairs; ++id) {
    waiters.emplace_back([&, id] {
      Slot& s = *slots[static_cast<size_t>(id)];

      for(int r=1; ; ++r) {
        while(!stop.load(std::memory_order_relaxed) &&
              phase.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        // First optimistic predicate check.  The main thread's phase release
        // orders the per-round reset before this load, so this should normally
        // read false unless the current notifier has already run.
        if(s.flag.load(std::memory_order_relaxed) == 0) {

          // Let the notifier run immediately after the first failed check.
          s.checked.store(r, std::memory_order_release);

          unsigned h = mix(static_cast<unsigned>(r) * 1315423911u
                         + static_cast<unsigned>(id) * 2654435761u);

          // Vary the timing so notify_one sometimes runs before prepare_wait,
          // sometimes while the waiter is in pre-wait, and sometimes near the
          // second predicate check.
          burn(h & 127u);
          if((h & 31u) == 0u) {
            std::this_thread::yield();
          }

          s.notifier.prepare_wait(0);

          burn((h >> 7) & 255u);
          if((h & 63u) == 1u) {
            std::this_thread::yield();
          }

          if(s.flag.load(std::memory_order_relaxed) == 0) {
            s.notifier.commit_wait(0);
          }
          else {
            s.notifier.cancel_wait(0);
          }
        }
        else {
          // Unexpected but legal if the notifier wins very early.  Publish this
          // so the notifier thread for the round cannot remain waiting.
          s.checked.store(r, std::memory_order_release);
        }

        s.done.store(r, std::memory_order_release);
      }
    });

    notifiers.emplace_back([&, id] {
      Slot& s = *slots[static_cast<size_t>(id)];

      for(int r=1; ; ++r) {
        while(!stop.load(std::memory_order_relaxed) &&
              phase.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        while(!stop.load(std::memory_order_relaxed) &&
              s.checked.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        unsigned h = mix(static_cast<unsigned>(r) * 2246822519u
                       + static_cast<unsigned>(id) * 3266489917u
                       + 0x9e3779b9u);

        burn(h & 191u);
        if((h & 127u) == 3u) {
          std::this_thread::yield();
        }

        // Predicate update followed by notify_one: this is the condition the
        // two-phase protocol is supposed to protect against lost wakeups.
        s.flag.store(1, std::memory_order_relaxed);
        s.notifier.notify_one();
        s.notified.store(r, std::memory_order_release);
      }
    });
  }

  const auto deadline = clock::now() + std::chrono::seconds(20);

  for(int r=1; r<=MAX_ROUNDS; ++r) {

    if(clock::now() >= deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    for(int i=0; i<pairs; ++i) {
      slots[static_cast<size_t>(i)]->flag.store(0, std::memory_order_relaxed);
    }

    phase.store(r, std::memory_order_release);

    const auto round_start = clock::now();

    for(;;) {
      int done_count = 0;
      int notified_count = 0;

      for(int i=0; i<pairs; ++i) {
        Slot& s = *slots[static_cast<size_t>(i)];
        if(s.done.load(std::memory_order_acquire) >= r) {
          ++done_count;
        }
        if(s.notified.load(std::memory_order_acquire) >= r) {
          ++notified_count;
        }
      }

      if(done_count == pairs && notified_count == pairs) {
        break;
      }

      auto elapsed = clock::now() - round_start;

      if(elapsed > std::chrono::milliseconds(1000)) {
        for(int i=0; i<pairs; ++i) {
          Slot& s = *slots[static_cast<size_t>(i)];
          if(s.checked.load(std::memory_order_acquire) >= r &&
             s.notified.load(std::memory_order_acquire) >= r &&
             s.done.load(std::memory_order_acquire) < r &&
             s.flag.load(std::memory_order_relaxed) == 1 &&
             s.notifier.num_waiters() > 0) {
            std::fprintf(stderr,
                         "stuck pair=%d round=%d num_waiters=%zu\n",
                         i, r, s.notifier.num_waiters());
            fail("lost wakeup: waiter remained committed after notify_one with predicate true");
          }
        }
      }

      if(elapsed > std::chrono::milliseconds(2500)) {
        std::fprintf(stderr,
                     "timeout round=%d done=%d/%d notified=%d/%d\n",
                     r, done_count, pairs, notified_count, pairs);
        fail("round did not complete after notification");
      }

      std::this_thread::yield();
    }
  }

  stop.store(true, std::memory_order_release);
  phase.store(STOP_PHASE, std::memory_order_release);

  for(int i=0; i<pairs; ++i) {
    slots[static_cast<size_t>(i)]->notifier.notify_all();
  }

  for(auto& t : notifiers) {
    t.join();
  }

  for(int i=0; i<pairs; ++i) {
    slots[static_cast<size_t>(i)]->notifier.notify_all();
  }

  for(auto& t : waiters) {
    t.join();
  }

  for(auto* s : slots) {
    delete s;
  }

  return 0;
}

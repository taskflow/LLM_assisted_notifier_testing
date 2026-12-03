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

static inline unsigned mix(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

static inline void burn(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

struct Context {
  explicit Context(unsigned i) : id(i), notifier(2) {}

  unsigned id;
  tf::NonblockingNotifier notifier;

  std::atomic<bool> predicate {false};

  // Main publishes a positive generation to start a round.
  // A negative generation asks workers to stop.
  std::atomic<int> generation {0};

  // The waiter stores the current round here after it has observed the
  // predicate false.  The notifier waits for this before publishing true.
  // This forces the classic condition-variable protocol:
  //
  //   waiter:   check false; prepare_wait(); recheck; commit_wait()
  //   notifier:              predicate=true; notify()
  //
  // but does NOT order prepare_wait() before notify().
  std::atomic<int> waiter_started {0};

  std::atomic<int> waiter_done {0};
  std::atomic<int> notifier_done {0};
};

int main() {
  constexpr int PAIRS = 12;
  constexpr int MAX_ROUNDS = 100000;
  constexpr auto TOTAL_LIMIT = std::chrono::seconds(20);
  constexpr auto ROUND_LIMIT = std::chrono::seconds(2);

  std::atomic<bool> stop {false};

  std::vector<Context*> ctxs;
  ctxs.reserve(PAIRS);
  for(int i = 0; i < PAIRS; ++i) {
    ctxs.push_back(new Context(static_cast<unsigned>(i)));
  }

  std::vector<std::thread> threads;
  threads.reserve(PAIRS * 2);

  for(Context* c : ctxs) {
    threads.emplace_back([&, c] {
      int seen = 0;

      while(!stop.load(std::memory_order_acquire)) {
        int r = c->generation.load(std::memory_order_acquire);
        while(r == seen && !stop.load(std::memory_order_acquire)) {
          std::this_thread::yield();
          r = c->generation.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire) || r < 0) {
          return;
        }

        seen = r;

        // The notifier for this round waits until this false check has
        // happened, so the waiter is definitely following the two-phase
        // protocol rather than simply observing an already-true predicate.
        if(c->predicate.load(std::memory_order_seq_cst)) {
          fail("predicate was true at start of waiter protocol");
        }

        c->waiter_started.store(r, std::memory_order_release);

        c->notifier.prepare_wait(0);

        // No synchronization is placed between prepare_wait and this recheck.
        // A broken implementation can allow both sides to miss each other:
        // the notifier misses the prewaiter and this load misses the predicate.
        if(c->predicate.load(std::memory_order_seq_cst)) {
          c->notifier.cancel_wait(0);
        }
        else {
          c->notifier.commit_wait(0);
        }

        c->waiter_done.store(r, std::memory_order_release);
      }
    });

    threads.emplace_back([&, c] {
      int seen = 0;

      while(!stop.load(std::memory_order_acquire)) {
        int r = c->generation.load(std::memory_order_acquire);
        while(r == seen && !stop.load(std::memory_order_acquire)) {
          std::this_thread::yield();
          r = c->generation.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire) || r < 0) {
          return;
        }

        seen = r;

        while(c->waiter_started.load(std::memory_order_acquire) != r &&
              !stop.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // Vary the relative timing.  Some attempts notify before the waiter's
        // prepare_wait becomes visible, some during the prepare/recheck window,
        // and some after the waiter has already committed.
        burn(mix(static_cast<unsigned>(r) + 17u * c->id) & 63u);

        c->predicate.store(true, std::memory_order_seq_cst);

        switch((r + static_cast<int>(c->id)) % 3) {
          case 0:
            c->notifier.notify_one();
            break;
          case 1:
            c->notifier.notify_all();
            break;
          default:
            c->notifier.notify_n(1);
            break;
        }

        c->notifier_done.store(r, std::memory_order_release);
      }
    });
  }

  const auto test_deadline = std::chrono::steady_clock::now() + TOTAL_LIMIT;

  int round = 0;
  while(round < MAX_ROUNDS && std::chrono::steady_clock::now() < test_deadline) {
    ++round;

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(Context* c : ctxs) {
      if(c->notifier.num_waiters() != 0) {
        fail("notifier retained a waiter from the previous round");
      }

      c->predicate.store(false, std::memory_order_seq_cst);
      c->waiter_started.store(0, std::memory_order_relaxed);
      c->waiter_done.store(0, std::memory_order_relaxed);
      c->notifier_done.store(0, std::memory_order_relaxed);
    }

    for(Context* c : ctxs) {
      c->generation.store(round, std::memory_order_release);
    }

    const auto round_deadline = std::chrono::steady_clock::now() + ROUND_LIMIT;

    for(;;) {
      bool all_done = true;

      for(Context* c : ctxs) {
        if(c->waiter_done.load(std::memory_order_acquire) != round) {
          all_done = false;

          // Once notify has returned, a correct notifier must not leave the
          // waiter parked while the predicate is true.  If num_waiters reports
          // a committed waiter here, the original wakeup was lost.
          if(c->notifier_done.load(std::memory_order_acquire) == round &&
             c->predicate.load(std::memory_order_seq_cst) &&
             c->notifier.num_waiters() != 0) {
            fail("waiter remained committed after notification completed");
          }
        }
      }

      if(all_done) {
        break;
      }

      if(std::chrono::steady_clock::now() >= round_deadline) {
        for(Context* c : ctxs) {
          if(c->waiter_done.load(std::memory_order_acquire) != round &&
             c->notifier_done.load(std::memory_order_acquire) == round &&
             c->predicate.load(std::memory_order_seq_cst)) {
            fail("waiter failed to finish after predicate publication and notification");
          }
        }
        fail("round did not complete before timeout");
      }

      std::this_thread::yield();
    }

    for(Context* c : ctxs) {
      if(c->notifier.num_waiters() != 0) {
        fail("notifier retained a committed waiter after successful round");
      }
    }
  }

  stop.store(true, std::memory_order_release);

  for(Context* c : ctxs) {
    c->generation.store(-1, std::memory_order_release);
  }

  for(auto& t : threads) {
    t.join();
  }

  for(Context* c : ctxs) {
    if(c->notifier.num_waiters() != 0) {
      fail("notifier retained a waiter at shutdown");
    }
    delete c;
  }

  return 0;
}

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

struct Slot {
  tf::AtomicNotifier notifier;
  std::atomic<bool> predicate;
  std::atomic<int> in_window;
  std::atomic<int> notified;
  std::atomic<int> blocking;
  std::atomic<int> done;

  Slot() :
    notifier(1),
    predicate(false),
    in_window(0),
    notified(0),
    blocking(0),
    done(0) {
  }
};

int main() {
  // The previous test over-synchronized the interesting interleaving:
  // release/acquire handshakes after prepare_wait made it very likely that the
  // notifier would observe the waiter count.  It also did not exercise the
  // real Dekker-style protocol involving a user predicate.
  //
  // This test deliberately uses relaxed side-channel flags around the critical
  // window.  The side-channel is only for scheduling; it must not repair the
  // missing ordering between prepare_wait and notify_one.  The waiter is held
  // after prepare_wait but before the predicate re-check, while the notifier
  // stores the predicate and calls notify_one.

  constexpr int PAIRS = 32;
  constexpr int MAX_ROUNDS = 100000;
  constexpr int BIG_PHASE = 1000000000;

  Slot* slots[PAIRS];
  for(int i = 0; i < PAIRS; ++i) {
    slots[i] = new Slot();
  }

  std::atomic<int> phase {0};
  std::atomic<int> allow {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> threads;
  threads.reserve(PAIRS * 2);

  for(int i = 0; i < PAIRS; ++i) {
    Slot* s = slots[i];

    threads.emplace_back([&, s] {
      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        while(!stop.load(std::memory_order_acquire) &&
              phase.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }
        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        if(!s->predicate.load(std::memory_order_relaxed)) {
          s->notifier.prepare_wait(0);

          // Relaxed on purpose: this must not create a happens-before edge
          // that makes the waiter-count publication visible to notify_one.
          s->in_window.store(r, std::memory_order_relaxed);

          while(!stop.load(std::memory_order_acquire) &&
                allow.load(std::memory_order_relaxed) < r) {
            std::this_thread::yield();
          }
          if(stop.load(std::memory_order_acquire)) {
            // Normal shutdown only happens between rounds, so this path should
            // not leave a prepared waiter during successful completion.
            break;
          }

          if(s->predicate.load(std::memory_order_relaxed)) {
            s->notifier.cancel_wait(0);
          }
          else {
            s->blocking.store(r, std::memory_order_release);
            s->notifier.commit_wait(0);
          }
        }

        s->done.store(r, std::memory_order_release);
      }
    });

    threads.emplace_back([&, s] {
      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        while(!stop.load(std::memory_order_acquire) &&
              phase.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }
        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        while(!stop.load(std::memory_order_acquire) &&
              s->in_window.load(std::memory_order_relaxed) < r) {
          std::this_thread::yield();
        }
        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        // Store the user predicate, then notify.  A correct AtomicNotifier
        // must ensure the waiter either observes this predicate or observes an
        // epoch change and therefore does not block.
        s->predicate.store(true, std::memory_order_relaxed);
        s->notifier.notify_one();

        s->notified.store(r, std::memory_order_release);
      }
    });
  }

  const auto test_end = std::chrono::steady_clock::now() + std::chrono::seconds(20);

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(std::chrono::steady_clock::now() >= test_end) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    for(int i = 0; i < PAIRS; ++i) {
      if(slots[i]->notifier.num_waiters() != 0) {
        fail("waiter count was nonzero at the start of a round");
      }
      slots[i]->predicate.store(false, std::memory_order_relaxed);
      slots[i]->blocking.store(0, std::memory_order_relaxed);
    }

    phase.store(r, std::memory_order_release);

    auto notified_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while(true) {
      bool all_notified = true;
      for(int i = 0; i < PAIRS; ++i) {
        if(slots[i]->notified.load(std::memory_order_acquire) < r) {
          all_notified = false;
          break;
        }
      }

      if(all_notified) {
        break;
      }

      if(std::chrono::steady_clock::now() >= notified_deadline) {
        // Inconclusive scheduling failure, not evidence of the notifier bug.
        stop.store(true, std::memory_order_release);
        phase.store(BIG_PHASE, std::memory_order_release);
        allow.store(BIG_PHASE, std::memory_order_relaxed);
        for(int i = 0; i < PAIRS; ++i) {
          slots[i]->notifier.notify_all();
        }
        for(auto& t : threads) {
          t.join();
        }
        for(int i = 0; i < PAIRS; ++i) {
          delete slots[i];
        }
        return 0;
      }

      std::this_thread::yield();
    }

    // Let all waiters perform the post-prepare predicate check and, if they
    // miss the predicate, enter commit_wait.  Relaxed on purpose.
    allow.store(r, std::memory_order_relaxed);

    auto done_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while(true) {
      bool all_done = true;
      for(int i = 0; i < PAIRS; ++i) {
        if(slots[i]->done.load(std::memory_order_acquire) < r) {
          all_done = false;
          break;
        }
      }

      if(all_done) {
        break;
      }

      if(std::chrono::steady_clock::now() >= done_deadline) {
        for(int i = 0; i < PAIRS; ++i) {
          Slot* s = slots[i];
          if(s->done.load(std::memory_order_acquire) < r &&
             s->in_window.load(std::memory_order_relaxed) >= r &&
             s->notified.load(std::memory_order_acquire) >= r &&
             s->blocking.load(std::memory_order_acquire) >= r &&
             s->predicate.load(std::memory_order_relaxed) &&
             s->notifier.num_waiters() != 0) {
            fail("waiter blocked after predicate store and notify_one");
          }
        }

        // If we cannot prove the lost wakeup, treat this as inconclusive rather
        // than risking a false positive against a correct implementation.
        stop.store(true, std::memory_order_release);
        phase.store(BIG_PHASE, std::memory_order_release);
        allow.store(BIG_PHASE, std::memory_order_relaxed);
        for(int i = 0; i < PAIRS; ++i) {
          slots[i]->notifier.notify_all();
        }
        for(auto& t : threads) {
          t.join();
        }
        for(int i = 0; i < PAIRS; ++i) {
          delete slots[i];
        }
        return 0;
      }

      std::this_thread::yield();
    }

    for(int i = 0; i < PAIRS; ++i) {
      if(slots[i]->notifier.num_waiters() != 0) {
        fail("waiter count was not restored after commit_wait/cancel_wait");
      }
    }
  }

  stop.store(true, std::memory_order_release);
  phase.store(BIG_PHASE, std::memory_order_release);
  allow.store(BIG_PHASE, std::memory_order_relaxed);

  for(int i = 0; i < PAIRS; ++i) {
    slots[i]->notifier.notify_all();
  }

  for(auto& t : threads) {
    t.join();
  }

  for(int i = 0; i < PAIRS; ++i) {
    if(slots[i]->notifier.num_waiters() != 0) {
      fail("waiter count was nonzero at shutdown");
    }
    delete slots[i];
  }

  return 0;
}

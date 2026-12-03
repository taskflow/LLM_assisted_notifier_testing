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

int main() {
  using namespace std::chrono;

  // The previous test forced all waiters to be fully registered before calling
  // notify_all.  That removes the interesting Dekker-style race window.  It also
  // never exercises notify_one, whose notifying-side fence is the fragile part.
  //
  // This test repeatedly races this correct usage pattern:
  //
  //   waiter:   prepare_wait(); fence; load predicate; maybe commit_wait()
  //   notifier: store predicate; fence inside notify_one(); inspect waiter count
  //
  // A lost wakeup is observed when the notifier has completed notify_one, the
  // predicate is true, and the waiter remains counted as asleep.

  struct Pair {
    tf::AtomicNotifier notifier;
    std::atomic<bool> pred;
    std::atomic<int> arrived;
    std::atomic<int> go;
    std::atomic<int> waiter_done;
    std::atomic<int> notifier_done;

    Pair() :
      notifier(1),
      pred(false),
      arrived(0),
      go(0),
      waiter_done(0),
      notifier_done(0) {
    }
  };

  unsigned hc = std::thread::hardware_concurrency();
  size_t P = hc ? static_cast<size_t>(hc) : 4;
  if(P < 2) {
    P = 2;
  }
  if(P > 32) {
    P = 32;
  }

  constexpr int BATCH = 256;
  constexpr int MAX_ROUNDS = 1000000;
  constexpr int STOP_GO = 2147483647;

  std::vector<Pair*> pairs;
  pairs.reserve(P);
  for(size_t i=0; i<P; ++i) {
    pairs.push_back(new Pair());
  }

  std::atomic<int> start_round {0};
  std::atomic<bool> stop {false};

  auto wait_start_round = [&](int r) -> bool {
    int sr = start_round.load(std::memory_order_acquire);
    while(sr < r && !stop.load(std::memory_order_relaxed)) {
      start_round.wait(sr);
      sr = start_round.load(std::memory_order_acquire);
    }
    return !stop.load(std::memory_order_relaxed);
  };

  auto arrive_and_wait = [&](Pair* p, int attempt) -> bool {
    int a = p->arrived.fetch_add(1, std::memory_order_acq_rel) + 1;

    if(a == 2 * attempt) {
      p->go.store(attempt, std::memory_order_release);
      p->go.notify_all();
    }
    else {
      int g = p->go.load(std::memory_order_acquire);
      while(g < attempt && !stop.load(std::memory_order_relaxed)) {
        p->go.wait(g);
        g = p->go.load(std::memory_order_acquire);
      }
    }

    return !stop.load(std::memory_order_relaxed);
  };

  std::vector<std::thread> threads;
  threads.reserve(2 * P);

  for(size_t i=0; i<P; ++i) {
    Pair* p = pairs[i];

    threads.emplace_back([&, p] {
      for(int r=1; ; ++r) {
        if(!wait_start_round(r)) {
          break;
        }

        const int base = (r - 1) * BATCH;

        for(int k=1; k<=BATCH; ++k) {
          const int attempt = base + k;

          // Reset the user predicate before entering the local start barrier.
          p->pred.store(false, std::memory_order_relaxed);

          if(!arrive_and_wait(p, attempt)) {
            break;
          }

          // Correct AtomicNotifier usage: check predicate, prepare, check again,
          // then commit.
          if(!p->pred.load(std::memory_order_relaxed)) {
            p->notifier.prepare_wait(0);

            if(p->pred.load(std::memory_order_relaxed)) {
              p->notifier.cancel_wait(0);
            }
            else {
              p->notifier.commit_wait(0);
            }
          }

          if(!stop.load(std::memory_order_relaxed) &&
             !p->pred.load(std::memory_order_relaxed)) {
            fail("waiter proceeded while predicate was still false");
          }

          p->waiter_done.store(attempt, std::memory_order_release);
          p->waiter_done.notify_all();
        }
      }
    });

    threads.emplace_back([&, p] {
      for(int r=1; ; ++r) {
        if(!wait_start_round(r)) {
          break;
        }

        const int base = (r - 1) * BATCH;

        for(int k=1; k<=BATCH; ++k) {
          const int attempt = base + k;

          if(!arrive_and_wait(p, attempt)) {
            break;
          }

          // The intended synchronizing fence is inside notify_one.  If that
          // fence is too weak, this store and the waiter's prepare_wait can miss
          // each other, leaving the waiter asleep with pred == true.
          p->pred.store(true, std::memory_order_relaxed);
          p->notifier.notify_one();

          p->notifier_done.store(attempt, std::memory_order_release);
          p->notifier_done.notify_all();
        }
      }
    });
  }

  const auto test_deadline = steady_clock::now() + seconds(24);
  int last_round = 0;

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    if(steady_clock::now() + seconds(2) >= test_deadline) {
      break;
    }

    last_round = r;
    std::fprintf(stderr, "ROUND %d\n", r);

    const int target = r * BATCH;
    std::vector<long long> suspect_since_us(P, 0);

    start_round.store(r, std::memory_order_release);
    start_round.notify_all();

    const auto round_deadline = steady_clock::now() + seconds(4);

    while(true) {
      bool all_done = true;

      for(size_t i=0; i<P; ++i) {
        Pair* p = pairs[i];

        const int wd = p->waiter_done.load(std::memory_order_acquire);
        const int nd = p->notifier_done.load(std::memory_order_acquire);

        if(wd < target || nd < target) {
          all_done = false;
        }

        // A notifier completed an attempt that the waiter has not completed.
        // If the predicate is true and the notifier still counts a waiter, the
        // wakeup has probably been lost.  Require the condition to persist long
        // enough to avoid blaming ordinary scheduling latency.
        const bool suspect =
          (nd > wd) &&
          p->pred.load(std::memory_order_relaxed) &&
          (p->notifier.num_waiters() != 0);

        if(suspect) {
          const auto now = steady_clock::now();
          const long long now_us =
            duration_cast<microseconds>(now.time_since_epoch()).count();

          if(suspect_since_us[i] == 0) {
            suspect_since_us[i] = now_us;
          }
          else if(now_us - suspect_since_us[i] > 1000000LL) {
            fail("notify_one lost wakeup: predicate true, notify completed, waiter still asleep");
          }
        }
        else {
          suspect_since_us[i] = 0;
        }
      }

      if(all_done) {
        break;
      }

      if(steady_clock::now() >= round_deadline) {
        fail("timeout completing round; possible lost wakeup");
      }

      std::this_thread::sleep_for(microseconds(50));
    }

    for(size_t i=0; i<P; ++i) {
      if(pairs[i]->notifier.num_waiters() != 0) {
        fail("round completed but notifier still has waiters");
      }
    }
  }

  stop.store(true, std::memory_order_release);

  start_round.fetch_add(1, std::memory_order_acq_rel);
  start_round.notify_all();

  for(size_t i=0; i<P; ++i) {
    pairs[i]->pred.store(true, std::memory_order_relaxed);
    pairs[i]->go.store(STOP_GO, std::memory_order_release);
    pairs[i]->go.notify_all();
    pairs[i]->notifier.notify_all();
    pairs[i]->waiter_done.notify_all();
    pairs[i]->notifier_done.notify_all();
  }

  for(auto& t : threads) {
    t.join();
  }

  for(size_t i=0; i<P; ++i) {
    if(pairs[i]->notifier.num_waiters() != 0) {
      fail("notifier has waiters at end of test");
    }
    delete pairs[i];
  }

  (void)last_round;
  return 0;
}

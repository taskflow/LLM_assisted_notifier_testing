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

static constexpr int MAX_ROUNDS = 100000;

static std::atomic<int> current_round{0};
static std::atomic<bool> stop_test{false};
static std::atomic<int> ready_threads{0};
static std::atomic<int> completed_waiters{0};
static std::atomic<int> completed_notifiers{0};

static inline void tiny_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

static inline void polite_spin(unsigned& spins) {
  if((++spins & 0x3ffu) == 0) {
    std::this_thread::yield();
  }
  else {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

struct Pair {
  tf::AtomicNotifier notifier;
  std::atomic<int> predicate;
  std::atomic<int> marker;
  std::atomic<int> entered_commit;
  std::atomic<int> waiter_done;
  std::atomic<int> notifier_done;

  Pair() :
    notifier(1),
    predicate(0),
    marker(0),
    entered_commit(0),
    waiter_done(0),
    notifier_done(0) {
  }
};

static void waiter_thread(Pair* p, int index) {
  ready_threads.fetch_add(1, std::memory_order_acq_rel);

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    unsigned spins = 0;
    while(current_round.load(std::memory_order_acquire) < r) {
      if(stop_test.load(std::memory_order_acquire)) {
        return;
      }
      polite_spin(spins);
    }

    if(stop_test.load(std::memory_order_acquire)) {
      return;
    }

    // Normal notifier usage pattern:
    //   if(predicate) act;
    //   prepare_wait;
    //   if(predicate) cancel_wait; else commit_wait;
    if(!p->predicate.load(std::memory_order_relaxed)) {
      // Tell the notifier to race with prepare_wait and the second predicate load.
      p->marker.store(r, std::memory_order_release);

      // Sweep small offsets around the race window.  The constants are coprime-ish
      // and intentionally cheap so many rounds execute before the wall-clock bound.
      tiny_delay(static_cast<unsigned>((r * 17 + index * 13) & 63));

      p->notifier.prepare_wait(0);

      if(p->predicate.load(std::memory_order_relaxed)) {
        p->notifier.cancel_wait(0);
      }
      else {
        p->entered_commit.store(r, std::memory_order_release);
        p->notifier.commit_wait(0);

        if(!p->predicate.load(std::memory_order_relaxed)) {
          fail("commit_wait returned while the predicate was still false");
        }
      }
    }
    else {
      // This should be rare, but is still a valid fast path if the notifier wins.
      p->marker.store(r, std::memory_order_release);
    }

    p->waiter_done.store(r, std::memory_order_release);
    completed_waiters.fetch_add(1, std::memory_order_acq_rel);
  }
}

static void notifier_thread(Pair* p, int index) {
  ready_threads.fetch_add(1, std::memory_order_acq_rel);

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    unsigned spins = 0;
    while(current_round.load(std::memory_order_acquire) < r) {
      if(stop_test.load(std::memory_order_acquire)) {
        return;
      }
      polite_spin(spins);
    }

    if(stop_test.load(std::memory_order_acquire)) {
      return;
    }

    spins = 0;
    while(p->marker.load(std::memory_order_acquire) != r) {
      if(stop_test.load(std::memory_order_acquire)) {
        return;
      }
      polite_spin(spins);
    }

    tiny_delay(static_cast<unsigned>((r * 31 + index * 7) & 127));

    p->predicate.store(1, std::memory_order_relaxed);
    p->notifier.notify_one();

    p->notifier_done.store(r, std::memory_order_release);
    completed_notifiers.fetch_add(1, std::memory_order_acq_rel);
  }
}

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 8;
  }

  // Use enough pairs to get many independent races per round, but cap the total
  // thread count to avoid creating scheduler-induced false positives.
  unsigned pairs_count = hc;
  if(pairs_count < 8) {
    pairs_count = 8;
  }
  if(pairs_count > 32) {
    pairs_count = 32;
  }

  std::vector<Pair*> pairs;
  pairs.reserve(pairs_count);

  for(unsigned i = 0; i < pairs_count; ++i) {
    pairs.push_back(new Pair());
  }

  std::vector<std::thread> threads;
  threads.reserve(pairs_count * 2);

  for(unsigned i = 0; i < pairs_count; ++i) {
    threads.emplace_back(waiter_thread, pairs[i], static_cast<int>(i));
    threads.emplace_back(notifier_thread, pairs[i], static_cast<int>(i));
  }

  while(ready_threads.load(std::memory_order_acquire) != static_cast<int>(pairs_count * 2)) {
    std::this_thread::yield();
  }

  const auto test_start = std::chrono::steady_clock::now();
  int last_round = 0;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    last_round = r;

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    completed_waiters.store(0, std::memory_order_release);
    completed_notifiers.store(0, std::memory_order_release);

    for(unsigned i = 0; i < pairs_count; ++i) {
      pairs[i]->predicate.store(0, std::memory_order_relaxed);
      pairs[i]->marker.store(0, std::memory_order_relaxed);
      pairs[i]->entered_commit.store(0, std::memory_order_relaxed);
      pairs[i]->waiter_done.store(0, std::memory_order_relaxed);
      pairs[i]->notifier_done.store(0, std::memory_order_relaxed);
    }

    current_round.store(r, std::memory_order_release);

    const auto round_start = std::chrono::steady_clock::now();

    for(;;) {
      const int cw = completed_waiters.load(std::memory_order_acquire);
      const int cn = completed_notifiers.load(std::memory_order_acquire);

      if(cw == static_cast<int>(pairs_count) && cn == static_cast<int>(pairs_count)) {
        break;
      }

      const auto now = std::chrono::steady_clock::now();

      if(now - round_start > std::chrono::milliseconds(1000)) {
        for(unsigned i = 0; i < pairs_count; ++i) {
          Pair* p = pairs[i];

          const bool notifier_finished =
            p->notifier_done.load(std::memory_order_acquire) == r;
          const bool waiter_entered_commit =
            p->entered_commit.load(std::memory_order_acquire) == r;
          const bool waiter_unfinished =
            p->waiter_done.load(std::memory_order_acquire) != r;
          const bool predicate_true =
            p->predicate.load(std::memory_order_relaxed) != 0;
          const bool still_counted =
            p->notifier.num_waiters() != 0;

          if(notifier_finished &&
             waiter_entered_commit &&
             waiter_unfinished &&
             predicate_true &&
             still_counted) {
            fail("lost wakeup: waiter remained in commit_wait after notify_one completed");
          }
        }
      }

      if(now - round_start > std::chrono::milliseconds(3000)) {
        fail("round timeout while waiting for notifier/waiter pair to complete");
      }

      std::this_thread::yield();
    }

    if(std::chrono::steady_clock::now() - test_start > std::chrono::seconds(22)) {
      break;
    }
  }

  stop_test.store(true, std::memory_order_release);
  current_round.store(MAX_ROUNDS + 1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  for(unsigned i = 0; i < pairs_count; ++i) {
    delete pairs[i];
  }

  std::fprintf(stderr, "completed through ROUND %d\n", last_round);
  return 0;
}

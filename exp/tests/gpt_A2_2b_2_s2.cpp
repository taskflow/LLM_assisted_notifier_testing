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

static constexpr int INNER_ATTEMPTS = 64;
static constexpr int MAX_ROUNDS = 100000;

struct Context {
  explicit Context(int i) : notifier(1), id(i) {}

  tf::AtomicNotifier notifier;
  const int id;

  std::atomic<int> batch_start {0};
  std::atomic<int> batch_done  {0};

  // Monotone per-context attempt counters.
  std::atomic<int> ready     {0};  // waiter has prepared and is about to commit
  std::atomic<int> notified  {0};  // notifier has returned from notify_one
  std::atomic<int> completed {0};  // waiter has returned from commit/cancel path

  std::atomic<bool> pred {false};
  std::atomic<bool> stop {false};
};

static inline void small_pause() {
  std::atomic_signal_fence(std::memory_order_seq_cst);
}

static bool wait_at_least(
  std::atomic<int>& value,
  int target,
  std::atomic<bool>& stop
) {
  unsigned spins = 0;
  while(value.load(std::memory_order_acquire) < target) {
    if(stop.load(std::memory_order_relaxed)) {
      return false;
    }
    if((++spins & 0x3ffu) == 0) {
      std::this_thread::yield();
    }
    else {
      small_pause();
    }
  }
  return true;
}

static void waiter_thread(Context* c) {
  int seq = 0;

  for(int round=1; round<=MAX_ROUNDS; ++round) {
    if(!wait_at_least(c->batch_start, round, c->stop)) {
      return;
    }

    for(int k=0; k<INNER_ATTEMPTS; ++k) {
      ++seq;

      c->pred.store(false, std::memory_order_release);

      c->notifier.prepare_wait(0);

      if(c->pred.load(std::memory_order_acquire)) {
        c->notifier.cancel_wait(0);
      }
      else {
        // This is deliberately immediately before commit_wait.  The notifier
        // spins on this edge, so its notify_one tends to overlap the waiter's
        // transition into atomic::wait.
        c->ready.store(seq, std::memory_order_release);
        c->notifier.commit_wait(0);
      }

      if(!c->pred.load(std::memory_order_acquire)) {
        fail("waiter returned while predicate was still false");
      }

      c->completed.store(seq, std::memory_order_release);
    }

    c->batch_done.store(round, std::memory_order_release);
  }
}

static void notifier_thread(Context* c) {
  const int total = MAX_ROUNDS * INNER_ATTEMPTS;

  for(int seq=1; seq<=total; ++seq) {
    if(!wait_at_least(c->ready, seq, c->stop)) {
      return;
    }

    // Vary the timing slightly across pairs and attempts.  Delay zero is kept
    // common; small nonzero delays sample nearby alignments without usually
    // letting the waiter get far past the critical transition.
    unsigned delay = static_cast<unsigned>((c->id * 13 + seq) & 15);
    for(unsigned i=0; i<delay; ++i) {
      small_pause();
    }

    c->pred.store(true, std::memory_order_release);
    c->notifier.notify_one();
    c->notified.store(seq, std::memory_order_release);
  }
}

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  int pairs = hc ? static_cast<int>(hc) * 2 : 8;
  if(pairs < 8) {
    pairs = 8;
  }
  if(pairs > 32) {
    pairs = 32;
  }

  std::vector<Context*> contexts;
  contexts.reserve(static_cast<size_t>(pairs));

  for(int i=0; i<pairs; ++i) {
    contexts.push_back(new Context(i));
  }

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(pairs) * 2);

  for(int i=0; i<pairs; ++i) {
    threads.emplace_back(waiter_thread, contexts[static_cast<size_t>(i)]);
    threads.emplace_back(notifier_thread, contexts[static_cast<size_t>(i)]);
  }

  const auto test_start = std::chrono::steady_clock::now();
  const auto soft_deadline = test_start + std::chrono::seconds(16);
  const auto stuck_timeout = std::chrono::seconds(7);

  for(int round=1; round<=MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() >= soft_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(Context* c : contexts) {
      c->batch_start.store(round, std::memory_order_release);
    }

    const auto round_start = std::chrono::steady_clock::now();

    for(;;) {
      bool all_done = true;
      for(Context* c : contexts) {
        if(c->batch_done.load(std::memory_order_acquire) < round) {
          all_done = false;
          break;
        }
      }

      if(all_done) {
        break;
      }

      if(std::chrono::steady_clock::now() - round_start > stuck_timeout) {
        for(Context* c : contexts) {
          const int bd = c->batch_done.load(std::memory_order_acquire);
          if(bd >= round) {
            continue;
          }

          const int rd = c->ready.load(std::memory_order_acquire);
          const int nt = c->notified.load(std::memory_order_acquire);
          const int cp = c->completed.load(std::memory_order_acquire);
          const bool pred = c->pred.load(std::memory_order_acquire);
          const size_t nw = c->notifier.num_waiters();

          std::fprintf(
            stderr,
            "stuck candidate: id=%d round=%d batch_done=%d ready=%d notified=%d completed=%d pred=%d num_waiters=%zu\n",
            c->id, round, bd, rd, nt, cp, pred ? 1 : 0, nw
          );

          // The notifier has already returned from notify_one for an attempt
          // the waiter has not completed; the predicate is true and the waiter
          // count is still nonzero.  With a correct notify_one this should not
          // persist for seconds.
          if(nt > cp && rd >= nt && pred && nw > 0) {
            fail("probable lost wakeup after notify_one");
          }
        }

        fail("round timed out before all waiters completed");
      }

      std::this_thread::yield();
    }
  }

  for(Context* c : contexts) {
    c->stop.store(true, std::memory_order_release);
    c->batch_start.store(MAX_ROUNDS + 1, std::memory_order_release);
  }

  for(std::thread& t : threads) {
    t.join();
  }

  for(Context* c : contexts) {
    delete c;
  }

  return 0;
}

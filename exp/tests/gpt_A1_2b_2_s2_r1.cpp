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

struct alignas(128) PaddedAtomicInt {
  std::atomic<int> v;
  PaddedAtomicInt() noexcept : v(0) {}
};

static inline void burn(unsigned n) {
  for(unsigned i=0; i<n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

int main() {
  using clock = std::chrono::steady_clock;

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  size_t N = static_cast<size_t>(hc) * 2;
  if(N < 8) {
    N = 8;
  }
  if(N > 64) {
    N = 64;
  }

  constexpr int MAX_ROUNDS = 20000;
  constexpr int STOP_PHASE = 1000000000;

  tf::AtomicNotifier notifier(N);

  PaddedAtomicInt predicate;
  PaddedAtomicInt phase;
  PaddedAtomicInt fire;
  PaddedAtomicInt ready;
  PaddedAtomicInt done;

  std::atomic<int> round_limit{MAX_ROUNDS};

  std::vector<std::thread> workers;
  workers.reserve(N);

  for(size_t i=0; i<N; ++i) {
    workers.emplace_back([&, i] {
      for(int r=1; ; ++r) {

        if(r > round_limit.load(std::memory_order_seq_cst)) {
          return;
        }

        size_t spins = 0;
        while(phase.v.load(std::memory_order_seq_cst) < r) {
          if(r > round_limit.load(std::memory_order_seq_cst)) {
            return;
          }
          if((++spins & 0x3ffu) == 0) {
            std::this_thread::yield();
          }
        }

        if(r > round_limit.load(std::memory_order_seq_cst)) {
          return;
        }

        // The controller resets the predicate before publishing this phase.
        // If this is already true, the round setup itself is broken.
        if(predicate.v.load(std::memory_order_relaxed) != 0) {
          fail("predicate was true before notify phase");
        }

        ready.v.fetch_add(1, std::memory_order_seq_cst);

        spins = 0;
        while(fire.v.load(std::memory_order_seq_cst) < r) {
          if(r > round_limit.load(std::memory_order_seq_cst)) {
            return;
          }
          if((++spins & 0x3ffu) == 0) {
            std::this_thread::yield();
          }
        }

        // Smear the workers slightly so that, in each round, some prepare_wait
        // calls race very tightly with the predicate store and notify, while
        // others arrive just before or just after it.
        unsigned skew =
          static_cast<unsigned>((static_cast<unsigned>(r) * 1103515245u) ^
                                (static_cast<unsigned>(i) * 2654435761u));
        burn((skew >> 27) & 63u);

        // This is the intended Dekker-style protocol:
        //   waiter:   publish waiter state, fence, re-check predicate
        //   notifier: publish predicate, fence, check waiter state
        //
        // The buggy implementation uses only a relaxed fence in prepare_wait.
        // The previous test released workers only after notify_all had already
        // completed, so it mostly tested "late waiter sees old predicate" rather
        // than the actual racing state/predicate exchange.  Here, fire is opened
        // first; the predicate store and notify race with workers entering
        // prepare_wait.
        notifier.prepare_wait(i);

        if(predicate.v.load(std::memory_order_relaxed) != r) {
          notifier.commit_wait(i);
        }
        else {
          notifier.cancel_wait(i);
        }

        if(predicate.v.load(std::memory_order_relaxed) != r) {
          fail("wait returned while predicate was still false");
        }

        done.v.fetch_add(1, std::memory_order_seq_cst);
      }
    });
  }

  const auto start = clock::now();
  const auto soft_stop = start + std::chrono::seconds(22);

  int completed_rounds = 0;

  auto wait_ready = [&](int r) {
    const auto deadline = clock::now() + std::chrono::seconds(3);
    size_t spins = 0;

    while(ready.v.load(std::memory_order_seq_cst) != static_cast<int>(N)) {
      if(clock::now() > deadline) {
        fail("worker did not reach pre-wait gate");
      }
      if((++spins & 0x3ffu) == 0) {
        std::this_thread::yield();
      }
      if(r > round_limit.load(std::memory_order_seq_cst)) {
        return;
      }
    }
  };

  for(int r=1; r<=MAX_ROUNDS; ++r) {

    if(r > 1 && clock::now() > soft_stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    if(notifier.num_waiters() != 0) {
      fail("round started with waiters still registered");
    }

    predicate.v.store(0, std::memory_order_relaxed);
    ready.v.store(0, std::memory_order_seq_cst);
    done.v.store(0, std::memory_order_seq_cst);

    phase.v.store(r, std::memory_order_seq_cst);

    wait_ready(r);

    // Open the gate before publishing the predicate.  This creates the race
    // that the notifier algorithm is supposed to handle: waiters are entering
    // prepare_wait while the notifying side stores the predicate and calls
    // notify_all.
    fire.v.store(r, std::memory_order_seq_cst);

    unsigned selector = static_cast<unsigned>(r & 255);
    unsigned delay;
    if(selector < 128) {
      delay = selector;
    }
    else if(selector < 192) {
      delay = (selector - 128u) * 8u;
    }
    else {
      delay = 1u << ((selector - 192u) & 12u);
    }
    burn(delay);

    predicate.v.store(r, std::memory_order_relaxed);
    notifier.notify_all();

    const auto lost_deadline = clock::now() + std::chrono::seconds(2);
    const auto hard_deadline = clock::now() + std::chrono::seconds(4);

    size_t spins = 0;
    while(done.v.load(std::memory_order_seq_cst) != static_cast<int>(N)) {
      const auto now = clock::now();

      if(now > lost_deadline && notifier.num_waiters() != 0) {
        fail("lost wakeup: predicate true but waiter remained registered");
      }

      if(now > hard_deadline) {
        fail("workers did not finish after notify");
      }

      if((++spins & 0x3ffu) == 0) {
        std::this_thread::yield();
      }
    }

    if(notifier.num_waiters() != 0) {
      fail("round completed with waiters still registered");
    }

    completed_rounds = r;
  }

  round_limit.store(completed_rounds, std::memory_order_seq_cst);
  phase.v.store(STOP_PHASE, std::memory_order_seq_cst);
  fire.v.store(STOP_PHASE, std::memory_order_seq_cst);

  for(auto& t : workers) {
    t.join();
  }

  return 0;
}

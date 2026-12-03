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

struct alignas(128) Slot {
  std::atomic<int> pred;
  std::atomic<int> checked;
  std::atomic<int> done;

  Slot() noexcept : pred(0), checked(0), done(0) {}
};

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

  constexpr int MAX_ROUNDS = 8000;
  constexpr int STOP_PHASE = 1000000000;

  tf::AtomicNotifier notifier(N);
  std::vector<Slot> slots(N);

  std::atomic<int> phase{0};
  std::atomic<int> prep_gate{0};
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
        while(phase.load(std::memory_order_seq_cst) < r) {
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

        // First predicate check: the controller has not yet stored r.
        if(slots[i].pred.load(std::memory_order_relaxed) == r) {
          fail("predicate was true before notify phase");
        }

        // Tell the controller this worker has observed the old predicate.
        slots[i].checked.store(r, std::memory_order_relaxed);

        spins = 0;
        while(prep_gate.load(std::memory_order_relaxed) < r) {
          if(r > round_limit.load(std::memory_order_seq_cst)) {
            return;
          }
          if((++spins & 0x3ffu) == 0) {
            std::this_thread::yield();
          }
        }

        // This is the critical protocol under test.  The notify already
        // happened while there were no waiters; a correct implementation must
        // make the following predicate check observe r and avoid sleeping.
        notifier.prepare_wait(i);

        if(slots[i].pred.load(std::memory_order_relaxed) != r) {
          notifier.commit_wait(i);
        }
        else {
          notifier.cancel_wait(i);
        }

        if(slots[i].pred.load(std::memory_order_relaxed) != r) {
          fail("wait returned while predicate was still false");
        }

        slots[i].done.store(r, std::memory_order_relaxed);
      }
    });
  }

  const auto start = clock::now();
  const auto soft_stop = start + std::chrono::seconds(18);

  int completed_rounds = 0;

  auto wait_for = [&](auto&& pred, const char* why) {
    const auto deadline = clock::now() + std::chrono::seconds(3);
    size_t spins = 0;

    while(!pred()) {
      if(clock::now() > deadline) {
        fail(why);
      }
      if((++spins & 0x3ffu) == 0) {
        std::this_thread::yield();
      }
    }
  };

  for(int r=1; r<=MAX_ROUNDS; ++r) {

    if(r > 1 && clock::now() > soft_stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    phase.store(r, std::memory_order_seq_cst);

    wait_for([&] {
      for(size_t i=0; i<N; ++i) {
        if(slots[i].checked.load(std::memory_order_relaxed) != r) {
          return false;
        }
      }
      return true;
    }, "worker did not reach pre-wait gate");

    if(notifier.num_waiters() != 0) {
      fail("waiter registered before prepare gate was opened");
    }

    // Publish the predicates, then notify while the waiter count is known to
    // be zero.  The following relaxed gate releases workers into prepare_wait.
    for(size_t i=0; i<N; ++i) {
      slots[i].pred.store(r, std::memory_order_relaxed);
    }

    notifier.notify_all();

    prep_gate.store(r, std::memory_order_relaxed);

    wait_for([&] {
      for(size_t i=0; i<N; ++i) {
        if(slots[i].done.load(std::memory_order_relaxed) != r) {
          return false;
        }
      }
      return true;
    }, "lost wakeup: predicate true but waiter did not finish");

    if(notifier.num_waiters() != 0) {
      fail("round completed with waiters still registered");
    }

    completed_rounds = r;
  }

  round_limit.store(completed_rounds, std::memory_order_seq_cst);
  phase.store(STOP_PHASE, std::memory_order_seq_cst);

  for(auto& t : workers) {
    t.join();
  }

  return 0;
}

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

using clock_type = std::chrono::steady_clock;

template <typename P>
bool wait_until(P&& pred, std::chrono::milliseconds timeout) {
  const auto deadline = clock_type::now() + timeout;
  while(!pred()) {
    if(clock_type::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

static inline void burn(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

int main() {
  // The earlier test waited for num_waiters() == N before notifying.  That
  // deliberately avoids the dangerous part of this algorithm: notification
  // racing with threads that have called prepare_wait() but have not yet
  // completed commit_wait().  This test pins every worker in that pre-commit
  // window, then exercises both notify_all and repeated notify_one, sometimes
  // before opening the commit gate and sometimes while commit_wait/_park are
  // racing with notification.
  constexpr int N = 32;
  constexpr int ROUNDS = 4000;

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> current_round {-1};
  std::atomic<int> released_round {-1};
  std::atomic<int> commit_gate {-1};

  std::atomic<int> poised {0};
  std::atomic<int> done {0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(int tid = 0; tid < N; ++tid) {
    threads.emplace_back([&, tid] {
      for(int r = 0; r < ROUNDS; ++r) {
        while(current_round.load(std::memory_order_seq_cst) != r) {
          std::this_thread::yield();
        }

        if(released_round.load(std::memory_order_seq_cst) == r) {
          fail("round was released before worker began waiting");
        }

        notifier.prepare_wait(static_cast<size_t>(tid));

        if(released_round.load(std::memory_order_seq_cst) == r) {
          notifier.cancel_wait(static_cast<size_t>(tid));
          fail("round was released before all workers were poised");
        }

        // All workers stop here after the second predicate check has failed,
        // but before commit_wait.  A correct notifier must not lose a
        // notification delivered while waiters are in this pre-wait state.
        poised.fetch_add(1, std::memory_order_seq_cst);

        while(commit_gate.load(std::memory_order_seq_cst) != r) {
          std::this_thread::yield();
        }

        notifier.commit_wait(static_cast<size_t>(tid));

        done.fetch_add(1, std::memory_order_seq_cst);
      }
    });
  }

  for(int r = 0; r < ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    poised.store(0, std::memory_order_seq_cst);
    done.store(0, std::memory_order_seq_cst);
    released_round.store(-1, std::memory_order_seq_cst);
    commit_gate.store(-1, std::memory_order_seq_cst);

    current_round.store(r, std::memory_order_seq_cst);

    if(!wait_until([&] {
      return poised.load(std::memory_order_seq_cst) == N;
    }, std::chrono::milliseconds(2000))) {
      std::fprintf(stderr, "round %d: only %d of %d workers reached the pre-commit window\n",
                   r, poised.load(std::memory_order_seq_cst), N);
      fail("timeout waiting for workers to become pre-waiters");
    }

    const int mode = r & 3;

    if(mode == 0) {
      // notify_all while all waiters are still pre-waiters.
      released_round.store(r, std::memory_order_seq_cst);
      notifier.notify_all();
      burn(64);
      commit_gate.store(r, std::memory_order_seq_cst);
    }
    else if(mode == 1) {
      // Let workers enter commit_wait first, then notify_all without waiting
      // for num_waiters().  This targets the commit_wait/_park race.
      commit_gate.store(r, std::memory_order_seq_cst);

      if(((r >> 2) & 1) != 0) {
        std::this_thread::yield();
      }
      else {
        burn(128);
      }

      if(done.load(std::memory_order_seq_cst) != 0) {
        fail("worker returned from commit_wait before any notification");
      }

      released_round.store(r, std::memory_order_seq_cst);
      notifier.notify_all();
    }
    else if(mode == 2) {
      // Repeated notify_one while all waiters are still pre-waiters.  Each
      // call should consume one pre-waiter ticket; after N calls every worker
      // must be able to complete commit_wait.
      released_round.store(r, std::memory_order_seq_cst);
      for(int i = 0; i < N; ++i) {
        notifier.notify_one();
      }
      burn(64);
      commit_gate.store(r, std::memory_order_seq_cst);
    }
    else {
      // Let workers race into commit_wait, then issue N notify_one calls
      // without waiting for committed waiter state.
      commit_gate.store(r, std::memory_order_seq_cst);

      if(((r >> 2) & 1) != 0) {
        std::this_thread::yield();
      }
      else {
        burn(128);
      }

      if(done.load(std::memory_order_seq_cst) != 0) {
        fail("worker returned from commit_wait before any notification");
      }

      released_round.store(r, std::memory_order_seq_cst);
      for(int i = 0; i < N; ++i) {
        notifier.notify_one();
        if((i & 7) == 7) {
          std::this_thread::yield();
        }
      }
    }

    if(!wait_until([&] {
      return done.load(std::memory_order_seq_cst) == N;
    }, std::chrono::milliseconds(2000))) {
      std::fprintf(stderr,
                   "round %d mode %d: done=%d of %d, num_waiters=%zu\n",
                   r, mode, done.load(std::memory_order_seq_cst), N,
                   notifier.num_waiters());
      fail("timeout after notification; likely lost wakeup");
    }

    if(notifier.num_waiters() != 0) {
      std::fprintf(stderr, "round %d mode %d: num_waiters after round is %zu\n",
                   r, mode, notifier.num_waiters());
      fail("waiters remained registered after all workers completed");
    }
  }

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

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

static inline void spin_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

int main() {
  using clock = std::chrono::steady_clock;

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 8;
  }

  size_t W = static_cast<size_t>(hc) * 2;
  if(W < 8) {
    W = 8;
  }
  if(W > 32) {
    W = 32;
  }

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> current_round {0};
  std::atomic<int> gate_round {0};
  std::atomic<int> armed {0};
  std::atomic<int> done {0};
  std::atomic<bool> stop {false};

  std::vector<std::atomic<int>> go(W);
  for(size_t i = 0; i < W; ++i) {
    go[i].store(0, std::memory_order_seq_cst);
  }

  std::vector<std::thread> workers;
  workers.reserve(W);

  for(size_t id = 0; id < W; ++id) {
    workers.emplace_back([&, id] {
      int seen = 0;

      while(!stop.load(std::memory_order_acquire)) {
        int r = current_round.load(std::memory_order_acquire);
        while(r == seen && !stop.load(std::memory_order_acquire)) {
          std::this_thread::yield();
          r = current_round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        seen = r;

        if(go[id].load(std::memory_order_seq_cst) != 0) {
          fail("per-waiter predicate leaked into the start of a round");
        }

        notifier.prepare_wait(id);

        // This is the final predicate check before commit_wait.  The main
        // thread waits until every worker has passed this point, then flips
        // the predicates and notifies.  This simulates preemption in the small
        // but critical window between the check and commit_wait.
        if(go[id].load(std::memory_order_seq_cst) != 0) {
          notifier.cancel_wait(id);
          fail("predicate became true before the controlled commit window");
        }

        armed.fetch_add(1, std::memory_order_relaxed);

        while(gate_round.load(std::memory_order_relaxed) != r &&
              !stop.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire) &&
           gate_round.load(std::memory_order_relaxed) != r) {
          notifier.cancel_wait(id);
          break;
        }

        unsigned mix =
          static_cast<unsigned>(id * 1103515245u) ^
          static_cast<unsigned>(r * 12345u);

        if((mix & 3u) == 0u) {
          std::this_thread::yield();
        }
        else {
          spin_delay(mix & 127u);
        }

        notifier.commit_wait(id);

        int old = go[id].exchange(0, std::memory_order_seq_cst);
        if(old != 1) {
          if(stop.load(std::memory_order_acquire)) {
            break;
          }
          fail("waiter returned from commit_wait without its predicate true");
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto global_deadline = clock::now() + std::chrono::seconds(23);
  const int max_rounds = 200000;

  auto cleanup = [&] {
    stop.store(true, std::memory_order_release);
    gate_round.fetch_add(1, std::memory_order_relaxed);
    current_round.fetch_add(1, std::memory_order_release);
    notifier.notify_all();

    for(auto& t : workers) {
      if(t.joinable()) {
        t.join();
      }
    }
  };

  for(int r = 1; r <= max_rounds; ++r) {
    if(clock::now() >= global_deadline) {
      cleanup();
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    for(size_t i = 0; i < W; ++i) {
      go[i].store(0, std::memory_order_seq_cst);
    }

    armed.store(0, std::memory_order_relaxed);
    done.store(0, std::memory_order_release);
    gate_round.store(0, std::memory_order_relaxed);

    current_round.store(r, std::memory_order_release);

    const auto arm_deadline = clock::now() + std::chrono::seconds(2);
    while(armed.load(std::memory_order_relaxed) < static_cast<int>(W)) {
      if(clock::now() >= global_deadline) {
        cleanup();
        return 0;
      }

      if(clock::now() >= arm_deadline) {
        cleanup();
        return 0;
      }

      std::this_thread::yield();
    }

    int mode = r % 6;

    if(mode == 0 || mode == 3) {
      // Notify while every worker is already in pre-wait and has already
      // performed its final false predicate check, but before it is allowed to
      // enter commit_wait.
      for(size_t i = 0; i < W; ++i) {
        go[i].store(1, std::memory_order_seq_cst);
      }

      for(size_t i = 0; i < W; ++i) {
        notifier.notify_one();
        if((i & 3u) == 0u) {
          std::this_thread::yield();
        }
      }

      gate_round.store(r, std::memory_order_relaxed);
    }
    else if(mode == 1 || mode == 4) {
      // Release workers first, then notify shortly afterward.  This makes
      // notify_one race with a mixture of pre-waiters, committers, and parked
      // waiters.
      gate_round.store(r, std::memory_order_relaxed);

      if(mode == 1) {
        spin_delay(64);
      }
      else {
        std::this_thread::yield();
        spin_delay(256);
      }

      for(size_t i = 0; i < W; ++i) {
        go[i].store(1, std::memory_order_seq_cst);
      }

      for(size_t i = 0; i < W; ++i) {
        notifier.notify_one();
        if((i & 7u) == 0u) {
          spin_delay(32);
        }
      }
    }
    else {
      // Let most workers commit and park, then use notify_all.  This checks the
      // committed-waiter path and also helps drain any waiter that lost a
      // notify_one race in the previous styles.
      gate_round.store(r, std::memory_order_relaxed);

      if(mode == 2) {
        std::this_thread::sleep_for(std::chrono::microseconds(5));
      }
      else {
        std::this_thread::yield();
        std::this_thread::sleep_for(std::chrono::microseconds(20));
      }

      for(size_t i = 0; i < W; ++i) {
        go[i].store(1, std::memory_order_seq_cst);
      }

      notifier.notify_all();
    }

    const auto round_deadline = clock::now() + std::chrono::milliseconds(750);

    while(done.load(std::memory_order_acquire) < static_cast<int>(W)) {
      if(clock::now() >= round_deadline) {
        size_t waiters = notifier.num_waiters();
        int remaining = 0;

        for(size_t i = 0; i < W; ++i) {
          remaining += go[i].load(std::memory_order_seq_cst);
        }

        std::fprintf(
          stderr,
          "round=%d mode=%d done=%d of %zu remaining_predicates=%d committed_waiters=%zu\n",
          r,
          mode,
          done.load(std::memory_order_acquire),
          W,
          remaining,
          waiters
        );

        fail("waiter slept after its predicate was made true and notification was issued");
      }

      if(clock::now() >= global_deadline) {
        cleanup();
        return 0;
      }

      std::this_thread::yield();
    }

    for(size_t i = 0; i < W; ++i) {
      if(go[i].load(std::memory_order_seq_cst) != 0) {
        std::fprintf(stderr, "round=%d waiter=%zu predicate_still_true\n", r, i);
        fail("round completed without every waiter consuming its own predicate");
      }
    }
  }

  cleanup();
  return 0;
}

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

template <typename Pred>
bool wait_until(Pred&& pred, std::chrono::steady_clock::time_point deadline) {
  int spins = 0;
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    if(spins++ < 1000) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  return true;
}

static inline void burn(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

int main() {
  using namespace std::chrono_literals;

  // The previous test forced the notifier to observe num_waiters()==1 before
  // notify_one, which serialized away the interesting Dekker-style race.
  //
  // This test instead runs the intended protocol:
  //
  //   waiter:   check predicate false; prepare_wait; recheck; commit/cancel
  //   notifier: store predicate true; notify_one
  //
  // The notify is deliberately raced against prepare_wait and the second
  // predicate check.  A missed wake leaves a waiter blocked with predicate=true.

  unsigned hc = std::thread::hardware_concurrency();
  int W = hc ? static_cast<int>(hc) : 4;
  if(W < 4) {
    W = 4;
  }
  if(W > 16) {
    W = 16;
  }

  constexpr int MAX_ROUNDS = 10000;

  auto start_time = std::chrono::steady_clock::now();
  auto stop_starting_rounds = start_time + 21s;

  std::vector<tf::AtomicNotifier*> notifiers;
  notifiers.reserve(W);
  for(int i = 0; i < W; ++i) {
    notifiers.push_back(new tf::AtomicNotifier(1));
  }

  std::vector<std::atomic<bool>> predicate(W);
  for(int i = 0; i < W; ++i) {
    predicate[i].store(false, std::memory_order_seq_cst);
  }

  std::atomic<int> round_no {0};
  std::atomic<int> launch_no {0};
  std::atomic<int> ready {0};
  std::atomic<int> done {0};
  std::atomic<bool> stopping {false};

  std::vector<std::thread> workers;
  workers.reserve(W);

  for(int id = 0; id < W; ++id) {
    workers.emplace_back([&, id] {
      int seen = 0;

      for(;;) {
        int r = round_no.load(std::memory_order_acquire);
        while(r == seen) {
          if(stopping.load(std::memory_order_acquire)) {
            return;
          }
          round_no.wait(seen, std::memory_order_acquire);
          r = round_no.load(std::memory_order_acquire);
        }

        if(stopping.load(std::memory_order_acquire)) {
          return;
        }

        seen = r;

        // First predicate check.  Main publishes each round only after resetting
        // all predicates to false, so workers should normally enter the wait
        // protocol every round.
        if(!predicate[id].load(std::memory_order_seq_cst)) {
          ready.fetch_add(1, std::memory_order_acq_rel);
          ready.notify_one();

          // Spin rather than sleeping here so that all workers begin
          // prepare_wait as close as possible to the main thread's notification.
          while(launch_no.load(std::memory_order_acquire) != r) {
            if(stopping.load(std::memory_order_acquire)) {
              return;
            }
            std::atomic_signal_fence(std::memory_order_seq_cst);
          }

          notifiers[id]->prepare_wait(0);

          // This is the crucial recheck.  If the notifier implementation lacks
          // the required ordering between prepare_wait and notify_one, both
          // sides may miss each other: this load may see false while notify_one
          // sees no waiter, causing commit_wait to block forever.
          if(predicate[id].load(std::memory_order_seq_cst)) {
            notifiers[id]->cancel_wait(0);
          }
          else {
            notifiers[id]->commit_wait(0);
          }
        }

        done.fetch_add(1, std::memory_order_acq_rel);
        done.notify_one();
      }
    });
  }

  int last_round = 0;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() >= stop_starting_rounds) {
      break;
    }

    last_round = round;

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(int i = 0; i < W; ++i) {
      predicate[i].store(false, std::memory_order_seq_cst);
    }

    ready.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    round_no.store(round, std::memory_order_release);
    round_no.notify_all();

    if(!wait_until([&] {
          return ready.load(std::memory_order_acquire) == W;
        }, std::chrono::steady_clock::now() + 3s)) {
      fail("workers did not reach the pre-prepare race point");
    }

    launch_no.store(round, std::memory_order_release);
    launch_no.notify_all();

    // Vary the timing.  Some rounds notify almost immediately after releasing
    // the workers; others let workers get closer to, or into, prepare_wait.
    switch(round & 15) {
      case 0:  break;
      case 1:  burn(1); break;
      case 2:  burn(4); break;
      case 3:  burn(16); break;
      case 4:  burn(64); break;
      case 5:  burn(256); break;
      case 6:  burn(1024); break;
      case 7:  std::this_thread::yield(); break;
      case 8:  burn(7); break;
      case 9:  burn(31); break;
      case 10: burn(127); break;
      case 11: burn(511); break;
      case 12: std::this_thread::sleep_for(std::chrono::microseconds(1)); break;
      case 13: burn(3); break;
      case 14: burn(73); break;
      case 15: burn(997); break;
    }

    // Notify each one-waiter notifier separately.  This keeps the test focused
    // on notify_one and avoids one waiter's epoch advance accidentally rescuing
    // another waiter.
    int start = (round * 7) % W;
    for(int k = 0; k < W; ++k) {
      int i = (start + k) % W;
      predicate[i].store(true, std::memory_order_seq_cst);
      notifiers[i]->notify_one();
    }

    if(!wait_until([&] {
          return done.load(std::memory_order_acquire) == W;
        }, std::chrono::steady_clock::now() + 3s)) {

      int waiter_count = 0;
      for(int i = 0; i < W; ++i) {
        waiter_count += static_cast<int>(notifiers[i]->num_waiters());
      }

      std::fprintf(
        stderr,
        "timeout in round %d: done=%d/%d, remaining notifier waiters=%d\n",
        round,
        done.load(std::memory_order_acquire),
        W,
        waiter_count
      );
      std::fflush(stderr);

      if(waiter_count > 0) {
        fail("lost wake: waiter remained blocked after predicate=true and notify_one");
      }
      else {
        fail("workers did not finish after notification");
      }
    }

    for(int i = 0; i < W; ++i) {
      if(notifiers[i]->num_waiters() != 0) {
        fail("completed round left a registered waiter behind");
      }
    }
  }

  stopping.store(true, std::memory_order_release);
  round_no.store(last_round + 1, std::memory_order_release);
  launch_no.store(last_round + 1, std::memory_order_release);
  round_no.notify_all();
  launch_no.notify_all();

  for(auto& t : workers) {
    t.join();
  }

  for(int i = 0; i < W; ++i) {
    if(notifiers[i]->num_waiters() != 0) {
      fail("notifier still has waiters at shutdown");
    }
    delete notifiers[i];
  }

  return 0;
}

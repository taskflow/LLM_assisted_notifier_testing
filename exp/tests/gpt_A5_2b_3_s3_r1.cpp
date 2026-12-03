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

  // Several independent waiter/notifier pairs increase the number of
  // store-buffering/Dekker races attempted per printed round without producing
  // excessive output.
  constexpr int PAIRS = 8;
  constexpr int BATCH = 1024;
  constexpr int ROUNDS = 2000;
  constexpr int BIG = 0x3fffffff;

  tf::AtomicNotifier* notifiers[PAIRS];

  std::atomic<bool> predicate[PAIRS];
  std::atomic<int> trial_phase[PAIRS];
  std::atomic<int> notify_done[PAIRS];
  std::atomic<int> progress[PAIRS];
  std::atomic<int> batch_done[PAIRS];

  for(int i = 0; i < PAIRS; ++i) {
    notifiers[i] = new tf::AtomicNotifier(1);
    predicate[i].store(false, std::memory_order_relaxed);
    trial_phase[i].store(0, std::memory_order_relaxed);
    notify_done[i].store(0, std::memory_order_relaxed);
    progress[i].store(0, std::memory_order_relaxed);
    batch_done[i].store(0, std::memory_order_relaxed);
  }

  std::atomic<bool> stop{false};
  std::atomic<int> start_round{0};

  std::thread waiters[PAIRS];
  std::thread notifiers_threads[PAIRS];

  for(int i = 0; i < PAIRS; ++i) {
    waiters[i] = std::thread([&, i] {
      int trial = 1;

      for(int round = 1; ; ++round) {
        while(start_round.load(std::memory_order_acquire) < round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        for(int b = 0; b < BATCH; ++b, ++trial) {
          predicate[i].store(false, std::memory_order_relaxed);

          // Release the notifier for this trial, then immediately execute the
          // waiter side of the Dekker protocol.  The notifier will store the
          // predicate and call notify_one concurrently.
          trial_phase[i].store(trial, std::memory_order_release);

          if(!predicate[i].load(std::memory_order_relaxed)) {
            // Vary the timing slightly.  Some trials attempt a very tight race;
            // others give the notifier a small chance to run before the waiter
            // publishes itself.
            if((trial & 7) == 3) {
              for(int k = 0; k < 64; ++k) {
                std::atomic_signal_fence(std::memory_order_seq_cst);
              }
            }
            else if((trial & 63) == 17) {
              std::this_thread::yield();
            }

            notifiers[i]->prepare_wait(0);

            if(!predicate[i].load(std::memory_order_relaxed)) {
              notifiers[i]->commit_wait(0);
            }
            else {
              notifiers[i]->cancel_wait(0);
            }
          }

          // Do not reset the predicate for the next trial until notify_one from
          // this trial has completed.
          while(notify_done[i].load(std::memory_order_acquire) < trial) {
            if(stop.load(std::memory_order_acquire)) {
              return;
            }
            std::this_thread::yield();
          }

          progress[i].store(trial, std::memory_order_release);
        }

        batch_done[i].store(round, std::memory_order_release);
      }
    });

    notifiers_threads[i] = std::thread([&, i] {
      for(int trial = 1; ; ++trial) {
        while(trial_phase[i].load(std::memory_order_acquire) < trial) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // This is the notifier side of the intended protocol.  A correct
        // notify_one must not be able to miss a concurrently preparing waiter
        // if that waiter also misses this predicate store.
        predicate[i].store(true, std::memory_order_relaxed);
        notifiers[i]->notify_one();

        notify_done[i].store(trial, std::memory_order_release);
      }
    });
  }

  const auto global_deadline = steady_clock::now() + seconds(23);

  for(int round = 0; round < ROUNDS; ++round) {
    if(steady_clock::now() > global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    const int target = round + 1;
    start_round.store(target, std::memory_order_release);

    const auto round_deadline = steady_clock::now() + seconds(5);

    while(true) {
      bool all_done = true;

      for(int i = 0; i < PAIRS; ++i) {
        if(batch_done[i].load(std::memory_order_acquire) < target) {
          all_done = false;
          break;
        }
      }

      if(all_done) {
        break;
      }

      if(steady_clock::now() > round_deadline) {
        for(int i = 0; i < PAIRS; ++i) {
          const int ph = trial_phase[i].load(std::memory_order_acquire);
          const int nd = notify_done[i].load(std::memory_order_acquire);
          const int pr = progress[i].load(std::memory_order_acquire);
          const size_t nw = notifiers[i]->num_waiters();

          if(batch_done[i].load(std::memory_order_acquire) < target &&
             ph > pr &&
             nd >= ph &&
             nw != 0) {
            fail("notify_one lost wake: notifier completed while waiter remained blocked");
          }
        }

        fail("round did not complete within timeout");
      }

      std::this_thread::yield();
    }

    for(int i = 0; i < PAIRS; ++i) {
      if(notifiers[i]->num_waiters() != 0) {
        fail("completed round left a registered waiter");
      }
    }
  }

  stop.store(true, std::memory_order_release);
  start_round.store(BIG, std::memory_order_release);

  for(int i = 0; i < PAIRS; ++i) {
    trial_phase[i].store(BIG, std::memory_order_release);
  }

  for(int i = 0; i < PAIRS; ++i) {
    waiters[i].join();
    notifiers_threads[i].join();
  }

  for(int i = 0; i < PAIRS; ++i) {
    if(notifiers[i]->num_waiters() != 0) {
      fail("notifier still has waiters at shutdown");
    }
    delete notifiers[i];
  }

  return 0;
}

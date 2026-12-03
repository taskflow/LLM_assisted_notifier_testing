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

#include <csignal>
#include <pthread.h>

namespace {

extern "C" void widen_window_signal_handler(int) {
  // Deliberately burn a small amount of time inside the interrupted worker.
  // If the signal lands after commit_wait's stack CAS and before _park's
  // store(kWaiting), it makes the lost-wakeup window much larger.
  for(int i=0; i<100000; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

}  // namespace

int main() {
  using clock = std::chrono::steady_clock;

  struct sigaction sa;
  sa.sa_handler = widen_window_signal_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  if(sigaction(SIGUSR1, &sa, nullptr) != 0) {
    fail("sigaction(SIGUSR1) failed");
  }

  const unsigned hc0 = std::thread::hardware_concurrency();
  const unsigned hc = hc0 ? hc0 : 4;

  size_t W = static_cast<size_t>(hc) * 12;
  if(W < 64) {
    W = 64;
  }
  if(W > 160) {
    W = 160;
  }

  const size_t S = hc >= 8 ? 8 : (hc >= 4 ? 4 : 2);
  const size_t B = hc >= 8 ? 4 : (hc >= 4 ? 2 : 0);

  constexpr int MAX_ROUNDS = 20000;
  const auto test_deadline = clock::now() + std::chrono::seconds(23);

  std::fprintf(
    stderr,
    "CONFIG waiters=%zu signalers=%zu burners=%zu hw=%u\n",
    W,
    S,
    B,
    hc
  );

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> generation{0};
  std::atomic<int> start_round{0};
  std::atomic<int> release_round{0};

  std::atomic<int> armed{0};
  std::atomic<int> committing{0};
  std::atomic<int> done{0};

  std::atomic<bool> stop_workers{false};
  std::atomic<bool> stop_signalers{false};
  std::atomic<bool> attack{false};
  std::atomic<bool> burn{true};

  std::vector<std::thread> burners;
  burners.reserve(B);
  for(size_t i=0; i<B; ++i) {
    burners.emplace_back([&, i] {
      unsigned long long x = 0x9e3779b97f4a7c15ull + static_cast<unsigned long long>(i);
      while(burn.load(std::memory_order_relaxed)) {
        for(int k=0; k<4096; ++k) {
          x = x * 2862933555777941757ULL + 3037000493ULL;
          std::atomic_signal_fence(std::memory_order_seq_cst);
        }
        std::this_thread::yield();
      }
      if(x == 0) {
        std::fprintf(stderr, "burner impossible value\n");
      }
    });
  }

  std::vector<std::thread> workers;
  workers.reserve(W);

  for(size_t wid=0; wid<W; ++wid) {
    workers.emplace_back([&, wid] {
      int local_round = 1;

      while(!stop_workers.load(std::memory_order_acquire)) {
        while(!stop_workers.load(std::memory_order_acquire) &&
              start_round.load(std::memory_order_acquire) < local_round) {
          std::this_thread::yield();
        }

        if(stop_workers.load(std::memory_order_acquire)) {
          break;
        }

        const int r = local_round;
        bool counted_armed = false;

        for(;;) {
          if(generation.load(std::memory_order_seq_cst) >= r) {
            break;
          }

          notifier.prepare_wait(wid);

          if(generation.load(std::memory_order_seq_cst) >= r) {
            notifier.cancel_wait(wid);
            break;
          }

          // All waiters stop here after the required second predicate check.
          // This models a valid preemption point between the second predicate
          // check and commit_wait, then releases the whole wave together.
          if(!counted_armed) {
            counted_armed = true;
            armed.fetch_add(1, std::memory_order_release);
          }

          while(release_round.load(std::memory_order_acquire) < r) {
            std::this_thread::yield();
          }

          committing.fetch_add(1, std::memory_order_release);
          notifier.commit_wait(wid);

          // Documented protocol: after commit_wait returns, re-check predicate.
        }

        done.fetch_add(1, std::memory_order_release);
        ++local_round;
      }
    });
  }

  std::vector<pthread_t> worker_handles;
  worker_handles.reserve(W);
  for(auto& t : workers) {
    worker_handles.push_back(t.native_handle());
  }

  std::vector<std::thread> signalers;
  signalers.reserve(S);

  for(size_t sid=0; sid<S; ++sid) {
    signalers.emplace_back([&, sid] {
      while(!stop_signalers.load(std::memory_order_acquire)) {
        if(!attack.load(std::memory_order_acquire)) {
          std::this_thread::yield();
          continue;
        }

        for(size_t i=sid; i<worker_handles.size(); i+=S) {
          pthread_kill(worker_handles[i], SIGUSR1);
        }

        // Do not sleep here.  The point is to repeatedly interrupt workers
        // while they are flowing through commit_wait.
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
    });
  }

  int completed_rounds = 0;

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    if(clock::now() >= test_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    attack.store(false, std::memory_order_release);
    armed.store(0, std::memory_order_release);
    committing.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    generation.store(r - 1, std::memory_order_seq_cst);
    start_round.store(r, std::memory_order_release);

    const auto arm_deadline = clock::now() + std::chrono::seconds(2);
    while(armed.load(std::memory_order_acquire) < static_cast<int>(W) &&
          clock::now() < arm_deadline) {
      std::this_thread::yield();
    }

    if(armed.load(std::memory_order_acquire) < static_cast<int>(W)) {
      std::fprintf(
        stderr,
        "GIVEUP: only %d/%zu workers reached pre-commit barrier in round %d\n",
        armed.load(std::memory_order_relaxed),
        W,
        r
      );

      generation.store(r, std::memory_order_seq_cst);
      release_round.store(r, std::memory_order_release);
      notifier.notify_all();

      const auto cleanup_deadline = clock::now() + std::chrono::seconds(1);
      while(done.load(std::memory_order_acquire) < static_cast<int>(W) &&
            clock::now() < cleanup_deadline) {
        notifier.notify_all();
        std::this_thread::yield();
      }
      break;
    }

    // Release the prepared waiters together.  They have all already performed
    // the documented second predicate check while generation was still false.
    attack.store(true, std::memory_order_release);
    release_round.store(r, std::memory_order_release);

    // Vary the instant at which the predicate and notify_all are published.
    // Waiting for some already-parked waiters guarantees a non-empty stack,
    // while the signal storm keeps other threads suspended at arbitrary points,
    // including the vulnerable post-CAS/pre-park interval.
    size_t target_waiters = 0;
    switch(r % 8) {
      case 0: target_waiters = 0; break;
      case 1: target_waiters = 1; break;
      case 2: target_waiters = W / 16 + 1; break;
      case 3: target_waiters = W / 8 + 1; break;
      case 4: target_waiters = W / 4 + 1; break;
      case 5: target_waiters = W / 3 + 1; break;
      case 6: target_waiters = W / 2 + 1; break;
      default: target_waiters = (W * 3) / 4 + 1; break;
    }

    const auto timing_deadline =
      clock::now() + std::chrono::microseconds(1500 + (r % 5) * 500);

    while(target_waiters != 0 &&
          notifier.num_waiters() < target_waiters &&
          clock::now() < timing_deadline) {
      std::this_thread::yield();
    }

    generation.store(r, std::memory_order_seq_cst);

    // Primary attack: notify_all removes the whole visible stack and unparks it.
    // A waiter interrupted after pushing itself onto the stack but before
    // _park's store(kWaiting) can be exchanged to kSignaled here and then
    // overwrite that signal with kWaiting when it resumes.
    notifier.notify_all();

    // A short burst keeps the round robust for correct implementations and
    // also catches waiters that were still in flight but did not have their
    // prewait ticket expired by the first notify_all.
    const auto burst_deadline = clock::now() + std::chrono::milliseconds(2);
    while(clock::now() < burst_deadline) {
      notifier.notify_all();
      notifier.notify_n(W);
      std::this_thread::yield();
    }

    const auto round_deadline = clock::now() + std::chrono::seconds(2);
    while(done.load(std::memory_order_acquire) < static_cast<int>(W) &&
          clock::now() < round_deadline) {
      std::this_thread::yield();
    }

    if(done.load(std::memory_order_acquire) < static_cast<int>(W)) {
      // Stop injecting signal delays before deciding this is a real lost wake.
      attack.store(false, std::memory_order_release);

      const auto rescue_deadline = clock::now() + std::chrono::seconds(1);
      while(done.load(std::memory_order_acquire) < static_cast<int>(W) &&
            clock::now() < rescue_deadline) {
        generation.store(r, std::memory_order_seq_cst);
        notifier.notify_all();
        notifier.notify_n(W);
        for(size_t i=0; i<W / 4 + 1; ++i) {
          notifier.notify_one();
        }
        std::this_thread::yield();
      }

      if(done.load(std::memory_order_acquire) < static_cast<int>(W)) {
        std::fprintf(
          stderr,
          "round=%d done=%d/%zu armed=%d/%zu committing=%d/%zu public_num_waiters=%zu\n",
          r,
          done.load(std::memory_order_relaxed),
          W,
          armed.load(std::memory_order_relaxed),
          W,
          committing.load(std::memory_order_relaxed),
          W,
          notifier.num_waiters()
        );
        fail("lost wakeup: waiter remained asleep after predicate=true and repeated notifications");
      }
    }

    attack.store(false, std::memory_order_release);
    completed_rounds = r;
  }

  attack.store(false, std::memory_order_release);

  stop_workers.store(true, std::memory_order_release);
  generation.fetch_add(1, std::memory_order_seq_cst);
  release_round.fetch_add(1, std::memory_order_release);
  start_round.fetch_add(1, std::memory_order_release);
  notifier.notify_all();

  for(auto& t : workers) {
    t.join();
  }

  stop_signalers.store(true, std::memory_order_release);
  for(auto& t : signalers) {
    t.join();
  }

  burn.store(false, std::memory_order_release);
  for(auto& t : burners) {
    t.join();
  }

  std::fprintf(stderr, "completed %d rounds without detecting a bug\n", completed_rounds);
  return 0;
}

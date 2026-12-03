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
  using clock = std::chrono::steady_clock;

  const unsigned hc0 = std::thread::hardware_concurrency();
  const unsigned hc = hc0 ? hc0 : 4;

  // Oversubscribe enough to encourage preemption between the stack CAS in
  // commit_wait and the subsequent store to kWaiting in _park, but cap the
  // count to keep the test bounded on large machines.
  size_t W = static_cast<size_t>(hc) * 8;
  if(W < 32) {
    W = 32;
  }
  if(W > 128) {
    W = 128;
  }

  const size_t H = W < 8 ? W : 8;  // notifier helper threads
  const size_t B = hc > 2 ? ((hc / 2) < 8 ? (hc / 2) : 8) : 0;

  constexpr int MAX_ROUNDS = 20000;
  const auto test_deadline = clock::now() + std::chrono::seconds(22);

  std::fprintf(stderr, "CONFIG waiters=%zu helpers=%zu burners=%zu hw=%u\n", W, H, B, hc);

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> generation{0};
  std::atomic<int> start_round{0};
  std::atomic<int> committing{0};
  std::atomic<int> done{0};

  std::atomic<int> notify_round{0};
  std::atomic<int> helpers_done{0};

  std::atomic<bool> stop_workers{false};
  std::atomic<bool> stop_helpers{false};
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

  std::vector<std::thread> helpers;
  helpers.reserve(H);
  for(size_t hid=0; hid<H; ++hid) {
    helpers.emplace_back([&, hid] {
      int last = 0;
      while(!stop_helpers.load(std::memory_order_acquire)) {
        int r = notify_round.load(std::memory_order_acquire);
        if(r == last) {
          std::this_thread::yield();
          continue;
        }
        last = r;
        if(stop_helpers.load(std::memory_order_acquire)) {
          break;
        }

        // A storm of notify_one calls spreads notification attempts across the
        // period in which waiters are moving from pre-wait to committed wait.
        const size_t calls = W * 2;
        for(size_t i=hid; i<calls; i+=H) {
          notifier.notify_one();
          if(((i + static_cast<size_t>(r) + hid) & 3u) == 0u) {
            std::this_thread::yield();
          }
        }

        helpers_done.fetch_add(1, std::memory_order_release);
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

        for(;;) {
          if(generation.load(std::memory_order_seq_cst) >= r) {
            break;
          }

          notifier.prepare_wait(wid);

          if(generation.load(std::memory_order_seq_cst) >= r) {
            notifier.cancel_wait(wid);
            break;
          }

          committing.fetch_add(1, std::memory_order_release);
          notifier.commit_wait(wid);

          // commit_wait can return because this waiter was notified while still
          // in the pre-wait phase, or because it actually parked and was woken.
          // Re-check the predicate exactly as the documented protocol requires.
        }

        done.fetch_add(1, std::memory_order_release);
        ++local_round;
      }
    });
  }

  int completed_rounds = 0;

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    if(clock::now() >= test_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    committing.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);
    helpers_done.store(0, std::memory_order_release);

    // generation is already r-1 from the previous completed round. Store it
    // anyway to make the intended false predicate explicit for this round.
    generation.store(r - 1, std::memory_order_seq_cst);
    start_round.store(r, std::memory_order_release);

    const auto arm_deadline = clock::now() + std::chrono::seconds(3);
    while(committing.load(std::memory_order_acquire) < static_cast<int>(W) &&
          clock::now() < arm_deadline) {
      std::this_thread::yield();
    }

    if(committing.load(std::memory_order_acquire) < static_cast<int>(W)) {
      // This is not evidence of a notifier bug; avoid reporting a false
      // positive on an extremely overloaded machine. Wake any armed waiters and
      // terminate cleanly.
      std::fprintf(
        stderr,
        "GIVEUP: only %d/%zu workers armed in round %d\n",
        committing.load(std::memory_order_relaxed),
        W,
        r
      );
      generation.store(r, std::memory_order_seq_cst);
      notifier.notify_all();
      auto end = clock::now() + std::chrono::seconds(1);
      while(done.load(std::memory_order_acquire) < static_cast<int>(W) &&
            clock::now() < end) {
        notifier.notify_all();
        std::this_thread::yield();
      }
      break;
    }

    // Vary the instant at which the predicate is published.  Waiting for a few
    // already-parked waiters ensures the stack is non-empty, while other waiters
    // are still likely to be in commit_wait on oversubscribed systems.
    size_t target_waiters = 0;
    switch(r & 3) {
      case 0: target_waiters = 0; break;
      case 1: target_waiters = 1; break;
      case 2: target_waiters = W / 4; break;
      default: target_waiters = W / 2; break;
    }

    if(target_waiters != 0) {
      const auto timing_deadline = clock::now() + std::chrono::microseconds(250);
      while(clock::now() < timing_deadline) {
        if(notifier.num_waiters() >= target_waiters) {
          break;
        }
        std::this_thread::yield();
      }
    }
    else {
      // Immediate-publication rounds target waiters still flowing through
      // commit_wait before most have actually parked.
      std::this_thread::yield();
    }

    generation.store(r, std::memory_order_seq_cst);

    // Start helper notifier storm.
    notify_round.store(r, std::memory_order_release);

    // The controller also participates.  Extra notifications after setting the
    // predicate are legal; correct implementations tolerate them.
    for(size_t i=0; i<W; ++i) {
      notifier.notify_one();
      if(((i + static_cast<size_t>(r)) & 7u) == 0u) {
        std::this_thread::yield();
      }
    }

    // Occasionally add notify_all, which is especially good at exposing the
    // post-CAS/pre-park overwrite race because it unparks an entire stack.
    if((r % 5) == 0) {
      notifier.notify_all();
    }

    const auto round_deadline = clock::now() + std::chrono::seconds(3);
    while(done.load(std::memory_order_acquire) < static_cast<int>(W) &&
          clock::now() < round_deadline) {
      std::this_thread::yield();
    }

    if(done.load(std::memory_order_acquire) < static_cast<int>(W)) {
      // Rescue phase: a correct implementation with merely delayed scheduling
      // should complete once the predicate is true and notify_all is repeated.
      const auto rescue_deadline = clock::now() + std::chrono::seconds(1);
      while(done.load(std::memory_order_acquire) < static_cast<int>(W) &&
            clock::now() < rescue_deadline) {
        generation.store(r, std::memory_order_seq_cst);
        notifier.notify_all();
        for(size_t i=0; i<W / 4 + 1; ++i) {
          notifier.notify_one();
        }
        std::this_thread::yield();
      }

      if(done.load(std::memory_order_acquire) < static_cast<int>(W)) {
        std::fprintf(
          stderr,
          "round=%d done=%d/%zu committing=%d/%zu public_num_waiters=%zu\n",
          r,
          done.load(std::memory_order_relaxed),
          W,
          committing.load(std::memory_order_relaxed),
          W,
          notifier.num_waiters()
        );
        fail("lost wakeup: waiters remained asleep after predicate=true and repeated notifications");
      }
    }

    const auto helper_deadline = clock::now() + std::chrono::seconds(1);
    while(helpers_done.load(std::memory_order_acquire) < static_cast<int>(H) &&
          clock::now() < helper_deadline) {
      std::this_thread::yield();
    }

    if(helpers_done.load(std::memory_order_acquire) < static_cast<int>(H)) {
      // Not a notifier correctness observation; stop rather than risk running
      // beyond the required time bound.
      std::fprintf(stderr, "GIVEUP: notifier helper lag in round %d\n", r);
      break;
    }

    completed_rounds = r;
  }

  stop_workers.store(true, std::memory_order_release);
  start_round.fetch_add(1, std::memory_order_release);

  for(auto& t : workers) {
    t.join();
  }

  stop_helpers.store(true, std::memory_order_release);
  notify_round.fetch_add(1, std::memory_order_release);

  for(auto& t : helpers) {
    t.join();
  }

  burn.store(false, std::memory_order_release);
  for(auto& t : burners) {
    t.join();
  }

  std::fprintf(stderr, "completed %d rounds without detecting a bug\n", completed_rounds);
  return 0;
}

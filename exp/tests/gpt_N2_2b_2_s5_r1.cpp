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

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  asm volatile("pause" ::: "memory");
#else
  asm volatile("" ::: "memory");
#endif
}

static inline void spin_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    cpu_relax();
    if((i & 1023u) == 1023u) {
      std::this_thread::yield();
    }
  }
}

static void notify_in_pattern(tf::NonblockingNotifier& notifier, size_t W, int r) {

  // Exercise more than notify_all.  The lost-wakeup bug is often easiest to
  // expose when the notifier has to consume prewaiters one ticket at a time.
  switch((r >> 3) & 3) {
    case 0:
      notifier.notify_all();
      break;

    case 1:
      for(size_t i = 0; i < W; ++i) {
        notifier.notify_one();
        if((i & 3u) == 3u) {
          spin_delay(4);
        }
      }
      break;

    case 2: {
      size_t a = W / 2;
      if(a == 0) {
        a = 1;
      }
      size_t b = W - a;
      notifier.notify_n(a);
      if(b) {
        spin_delay(8);
        notifier.notify_n(b);
      }
      break;
    }

    default: {
      size_t sent = 0;
      size_t chunk = W / 3 + 1;
      if(chunk >= W) {
        chunk = W - 1;
      }
      if(chunk == 0) {
        chunk = 1;
      }

      while(sent < W) {
        size_t n = chunk;
        if(n > W - sent) {
          n = W - sent;
        }
        notifier.notify_n(n);
        sent += n;
        spin_delay(6);
      }
      break;
    }
  }
}

int main() {

  using clock = std::chrono::steady_clock;

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  size_t W = static_cast<size_t>(hc);
  if(W < 4) {
    W = 4;
  }
  if(W > 16) {
    W = 16;
  }

  constexpr int MAX_ROUNDS = 1000000;
  constexpr auto RUN_BUDGET = std::chrono::seconds(20);
  constexpr auto ARM_WAIT = std::chrono::milliseconds(300);
  constexpr auto ROUND_TIMEOUT = std::chrono::seconds(2);

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> current_round {0};
  std::atomic<int> predicate_round {0};

  std::atomic<int> recheck_gate {0};
  std::atomic<int> commit_gate {0};

  std::atomic<int> prepared {0};
  std::atomic<int> ready_to_commit {0};
  std::atomic<int> done {0};
  std::atomic<int> started {0};

  std::atomic<bool> stop {false};

  std::vector<std::thread> workers;
  workers.reserve(W);

  for(size_t id = 0; id < W; ++id) {
    workers.emplace_back([&, id] {

      started.fetch_add(1, std::memory_order_release);

      int local_round = 0;

      for(;;) {

        int r = current_round.load(std::memory_order_acquire);
        while(r == local_round) {
          if(stop.load(std::memory_order_relaxed)) {
            return;
          }
          cpu_relax();
          r = current_round.load(std::memory_order_acquire);
        }

        if(r < 0 || stop.load(std::memory_order_relaxed)) {
          return;
        }

        local_round = r;

        if(predicate_round.load(std::memory_order_relaxed) == r) {
          done.fetch_add(1, std::memory_order_release);
          continue;
        }

        notifier.prepare_wait(id);
        prepared.fetch_add(1, std::memory_order_release);

        while(recheck_gate.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_relaxed)) {
            notifier.cancel_wait(id);
            return;
          }
          cpu_relax();
        }

        // This is the key difference from the weaker test: the waiter performs
        // the second predicate check while the predicate is still false, then
        // pauses before commit_wait.  A following notify must still be observed;
        // otherwise this waiter will park forever.
        if(predicate_round.load(std::memory_order_relaxed) == r) {
          notifier.cancel_wait(id);
          done.fetch_add(1, std::memory_order_release);
          continue;
        }

        ready_to_commit.fetch_add(1, std::memory_order_release);

        while(commit_gate.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_relaxed)) {
            notifier.commit_wait(id);
            return;
          }
          cpu_relax();
        }

        unsigned jitter =
          static_cast<unsigned>(
            (static_cast<unsigned>(r) * 1103515245u +
             static_cast<unsigned>(id) * 12345u) & 255u
          );
        spin_delay(jitter);

        notifier.commit_wait(id);

        done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto start_deadline = clock::now() + std::chrono::seconds(1);
  while(started.load(std::memory_order_acquire) < static_cast<int>(W)) {
    if(clock::now() >= start_deadline) {
      fail("worker threads did not start");
    }
    std::this_thread::yield();
  }

  const auto test_begin = clock::now();

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    if(clock::now() - test_begin >= RUN_BUDGET) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    prepared.store(0, std::memory_order_relaxed);
    ready_to_commit.store(0, std::memory_order_relaxed);
    done.store(0, std::memory_order_relaxed);
    recheck_gate.store(0, std::memory_order_relaxed);
    commit_gate.store(0, std::memory_order_relaxed);

    current_round.store(r, std::memory_order_release);

    const auto arm_begin = clock::now();
    while(prepared.load(std::memory_order_acquire) < static_cast<int>(W)) {
      if(clock::now() - arm_begin >= ARM_WAIT) {
        break;
      }
      cpu_relax();
    }

    recheck_gate.store(r, std::memory_order_release);

    const auto ready_begin = clock::now();
    while(ready_to_commit.load(std::memory_order_acquire) < static_cast<int>(W)) {
      if(clock::now() - ready_begin >= ARM_WAIT) {
        break;
      }
      cpu_relax();
    }

    const int armed = ready_to_commit.load(std::memory_order_acquire);

    // Vary the exact ordering around the commit transition.  In every case the
    // predicate is stored before notification, but the workers have already
    // performed their false recheck, so a correct notifier must wake/unblock
    // them even if notification happens before they actually park.
    switch(r & 7) {
      case 0:
        predicate_round.store(r, std::memory_order_relaxed);
        notify_in_pattern(notifier, W, r);
        commit_gate.store(r, std::memory_order_release);
        break;

      case 1:
        predicate_round.store(r, std::memory_order_relaxed);
        commit_gate.store(r, std::memory_order_release);
        notify_in_pattern(notifier, W, r);
        break;

      case 2:
        commit_gate.store(r, std::memory_order_release);
        predicate_round.store(r, std::memory_order_relaxed);
        notify_in_pattern(notifier, W, r);
        break;

      case 3:
        commit_gate.store(r, std::memory_order_release);
        spin_delay(32);
        predicate_round.store(r, std::memory_order_relaxed);
        notify_in_pattern(notifier, W, r);
        break;

      case 4:
        predicate_round.store(r, std::memory_order_relaxed);
        commit_gate.store(r, std::memory_order_release);
        spin_delay(64);
        notify_in_pattern(notifier, W, r);
        break;

      case 5:
        commit_gate.store(r, std::memory_order_release);
        spin_delay(128);
        predicate_round.store(r, std::memory_order_relaxed);
        notify_in_pattern(notifier, W, r);
        break;

      case 6:
        predicate_round.store(r, std::memory_order_relaxed);
        notify_in_pattern(notifier, W, r);
        spin_delay(64);
        commit_gate.store(r, std::memory_order_release);
        break;

      default:
        predicate_round.store(r, std::memory_order_relaxed);
        std::this_thread::yield();
        commit_gate.store(r, std::memory_order_release);
        spin_delay(16);
        notify_in_pattern(notifier, W, r);
        break;
    }

    const auto notify_time = clock::now();
    bool rescue_sent = false;

    while(done.load(std::memory_order_acquire) < static_cast<int>(W)) {

      const auto elapsed = clock::now() - notify_time;

      if(elapsed >= ROUND_TIMEOUT) {
        std::fprintf(
          stderr,
          "Diagnostic: done=%d prepared=%d ready_to_commit=%d armed=%d "
          "num_waiters=%zu W=%zu\n",
          done.load(std::memory_order_relaxed),
          prepared.load(std::memory_order_relaxed),
          ready_to_commit.load(std::memory_order_relaxed),
          armed,
          notifier.num_waiters(),
          W
        );

        if(armed > 0) {
          fail("lost wakeup: waiter rechecked false before notify but did not return from commit_wait");
        }
        else {
          fail("round did not complete after notification");
        }
      }

      // If the scheduler prevented some workers from reaching the targeted
      // window, an extra notification avoids turning that into a long,
      // uninteresting delay.  Fully armed rounds should not need this.
      if(armed < static_cast<int>(W) && !rescue_sent &&
         elapsed > std::chrono::milliseconds(250)) {
        notifier.notify_all();
        rescue_sent = true;
      }

      std::this_thread::yield();
    }
  }

  stop.store(true, std::memory_order_relaxed);
  current_round.store(-1, std::memory_order_release);

  for(auto& t : workers) {
    t.join();
  }

  return 0;
}

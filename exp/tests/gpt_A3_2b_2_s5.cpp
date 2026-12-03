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

static inline void spin_pause(unsigned& spins) {
  ++spins;
  if((spins & 0x3f) == 0) {
    std::this_thread::yield();
  }
  else {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

int main() {
  using clock = std::chrono::steady_clock;

  unsigned hc = std::thread::hardware_concurrency();
  size_t W = hc ? static_cast<size_t>(hc) * 2u : 32u;
  if(W < 16u) W = 16u;
  if(W > 64u) W = 64u;

  constexpr int MAX_ROUNDS = 10000;
  const auto global_start = clock::now();
  const auto global_stop  = global_start + std::chrono::seconds(20);
  const auto per_wait     = std::chrono::seconds(2);

  tf::AtomicNotifier notifier(W);

  std::atomic<int> phase{0};
  std::atomic<int> fire{0};
  std::atomic<int> predicate{0};
  std::atomic<int> ready{0};
  std::atomic<int> done{0};
  std::atomic<int> started{0};
  std::atomic<int> stop{0};

  std::vector<std::thread> threads;
  threads.reserve(W);

  for(size_t i=0; i<W; ++i) {
    threads.emplace_back([&, i] {
      started.fetch_add(1, std::memory_order_release);

      int last = 0;

      for(;;) {
        unsigned spins = 0;
        int r = phase.load(std::memory_order_acquire);

        while(r == last) {
          if(stop.load(std::memory_order_relaxed)) {
            return;
          }
          spin_pause(spins);
          r = phase.load(std::memory_order_acquire);
        }

        if(r < 0 || stop.load(std::memory_order_relaxed)) {
          return;
        }

        notifier.prepare_wait(i);

        // Keep the predicate check immediately after prepare_wait, then
        // deliberately widen the pre-commit window. A correct notifier must
        // tolerate notification in this interval by changing the epoch.
        if(predicate.load(std::memory_order_relaxed)) {
          notifier.cancel_wait(i);
          done.fetch_add(1, std::memory_order_release);
          last = r;
          continue;
        }

        ready.fetch_add(1, std::memory_order_relaxed);

        spins = 0;
        while(fire.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_relaxed)) {
            return;
          }
          spin_pause(spins);
        }

        notifier.commit_wait(i);
        done.fetch_add(1, std::memory_order_release);
        last = r;
      }
    });
  }

  auto wait_for_count = [&](std::atomic<int>& counter, int target, const char* why) {
    const auto deadline = clock::now() + per_wait;
    unsigned spins = 0;
    while(counter.load(std::memory_order_acquire) < target) {
      if(clock::now() > deadline) {
        fail(why);
      }
      spin_pause(spins);
    }
  };

  wait_for_count(started, static_cast<int>(W), "worker threads did not start");

  auto do_notify = [&](int r) {
    if((r & 2) == 0) {
      notifier.notify_all();
    }
    else {
      for(size_t k=0; k<W; ++k) {
        notifier.notify_one();
      }
    }
  };

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    if(clock::now() > global_stop) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    predicate.store(0, std::memory_order_relaxed);
    ready.store(0, std::memory_order_relaxed);
    done.store(0, std::memory_order_relaxed);
    fire.store(0, std::memory_order_relaxed);

    phase.store(r, std::memory_order_release);

    wait_for_count(ready, static_cast<int>(W), "not all waiters reached the commit window");

    if((r & 1) == 0) {
      // Pre-commit notification: all waiters have prepared and checked the
      // predicate, but none has entered atomic::wait yet. This is the most
      // direct lost-wakeup stress case.
      for(int k=0; k<200; ++k) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
      predicate.store(1, std::memory_order_relaxed);
      do_notify(r);
      fire.store(r, std::memory_order_release);
    }
    else {
      // Blocked notification: let waiters enter commit_wait first, then notify.
      fire.store(r, std::memory_order_release);
      std::this_thread::sleep_for(std::chrono::microseconds(100));
      predicate.store(1, std::memory_order_relaxed);
      do_notify(r);
    }

    wait_for_count(done, static_cast<int>(W), "waiter did not wake after notification");
  }

  stop.store(1, std::memory_order_relaxed);
  phase.store(-1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

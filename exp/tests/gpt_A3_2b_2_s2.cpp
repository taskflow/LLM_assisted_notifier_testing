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

  unsigned hc = std::thread::hardware_concurrency();
  size_t N = hc ? static_cast<size_t>(hc) : 8;
  if(N < 4) N = 4;
  if(N > 16) N = 16;

  constexpr int PULSES_PER_ROUND = 32;
  constexpr int MAX_ROUNDS = 200000;
  const auto global_deadline = clock::now() + std::chrono::seconds(22);

  tf::AtomicNotifier notifier(N);

  std::atomic<bool> stop {false};
  std::atomic<int> seq {0};

  std::vector<std::atomic<int>> ready(N);
  std::vector<std::atomic<int>> ack(N);
  std::vector<std::atomic<int>> stage(N);

  for(size_t i=0; i<N; ++i) {
    ready[i].store(0, std::memory_order_relaxed);
    ack[i].store(0, std::memory_order_relaxed);
    stage[i].store(0, std::memory_order_relaxed);
  }

  std::vector<std::thread> workers;
  workers.reserve(N);

  for(size_t id=0; id<N; ++id) {
    workers.emplace_back([&, id] {
      int local = 0;

      while(!stop.load(std::memory_order_relaxed)) {

        int observed = seq.load(std::memory_order_relaxed);
        if(observed != local) {
          local = observed;
          ack[id].store(local, std::memory_order_relaxed);
          continue;
        }

        const int target = local + 1;

        // Stage 1: this thread has checked the predicate and found it false.
        // The driver waits for all threads to reach this point, then advances
        // the predicate and notifies.  The short delay keeps the waiter in the
        // vulnerable pre-prepare window while still adding timing variation.
        stage[id].store(1, std::memory_order_relaxed);
        ready[id].store(target, std::memory_order_relaxed);

        if(((target + static_cast<int>(id)) & 3) == 0) {
          std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
        else {
          const int spins = 400 + static_cast<int>((id * 97 + target * 13) & 1023);
          for(int k=0; k<spins; ++k) {
            std::atomic_signal_fence(std::memory_order_seq_cst);
            if((k & 127) == 0) std::this_thread::yield();
          }
        }

        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        stage[id].store(2, std::memory_order_relaxed);
        notifier.prepare_wait(id);

        if(seq.load(std::memory_order_relaxed) != local ||
           stop.load(std::memory_order_relaxed)) {
          notifier.cancel_wait(id);
          local = seq.load(std::memory_order_relaxed);
          ack[id].store(local, std::memory_order_relaxed);
          stage[id].store(0, std::memory_order_relaxed);
          continue;
        }

        // Stage 3 means the waiter is about to block even though, in the
        // intended stressed interleaving, the notifier has already advanced
        // the predicate and called notify_all.
        stage[id].store(3, std::memory_order_relaxed);
        notifier.commit_wait(id);
        stage[id].store(4, std::memory_order_relaxed);

        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        int now = seq.load(std::memory_order_relaxed);
        if(now == local) {
          fail("commit_wait returned while the predicate was still false");
        }

        local = now;
        ack[id].store(local, std::memory_order_relaxed);
        stage[id].store(0, std::memory_order_relaxed);
      }

      stage[id].store(9, std::memory_order_relaxed);
    });
  }

  auto all_ready = [&](int target) {
    for(size_t i=0; i<N; ++i) {
      if(ready[i].load(std::memory_order_relaxed) < target) {
        return false;
      }
    }
    return true;
  };

  auto all_acked = [&](int target) {
    for(size_t i=0; i<N; ++i) {
      if(ack[i].load(std::memory_order_relaxed) < target) {
        return false;
      }
    }
    return true;
  };

  int current = 0;

  for(int round=0; round<MAX_ROUNDS; ++round) {
    if(clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(int p=0; p<PULSES_PER_ROUND; ++p) {
      if(clock::now() >= global_deadline) {
        goto done;
      }

      const int target = current + 1;

      auto ready_deadline = clock::now() + std::chrono::seconds(3);
      while(!all_ready(target)) {
        if(clock::now() > ready_deadline) {
          fail("workers did not reach the pre-prepare window in time");
        }
        std::this_thread::yield();
      }

      // Predicate update followed by notification.  The predicate is relaxed on
      // purpose; AtomicNotifier's documented protocol is responsible for the
      // Dekker-style ordering via its fences.
      seq.store(target, std::memory_order_relaxed);
      notifier.notify_all();

      bool rescued = false;
      auto start_wait = clock::now();

      while(!all_acked(target)) {
        auto now = clock::now();

        if(!rescued && now - start_wait > std::chrono::milliseconds(100)) {
          bool someone_blocking = false;
          for(size_t i=0; i<N; ++i) {
            if(ack[i].load(std::memory_order_relaxed) < target &&
               stage[i].load(std::memory_order_relaxed) == 3) {
              someone_blocking = true;
            }
          }

          if(someone_blocking || notifier.num_waiters() != 0) {
            rescued = true;
            notifier.notify_all();
            auto rescue_deadline = clock::now() + std::chrono::milliseconds(300);

            while(!all_acked(target) && clock::now() < rescue_deadline) {
              std::this_thread::yield();
            }

            if(all_acked(target)) {
              fail("lost wakeup: progress required an extra notify_all");
            }

            fail("lost wakeup: waiter remained asleep after predicate advanced");
          }
        }

        if(now - start_wait > std::chrono::seconds(3)) {
          fail("predicate advanced but not all waiters acknowledged it");
        }

        std::this_thread::yield();
      }

      current = target;
    }
  }

done:
  stop.store(true, std::memory_order_relaxed);
  seq.fetch_add(1, std::memory_order_relaxed);
  notifier.notify_all();

  for(auto& t : workers) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still has waiters after shutdown");
  }

  return 0;
}

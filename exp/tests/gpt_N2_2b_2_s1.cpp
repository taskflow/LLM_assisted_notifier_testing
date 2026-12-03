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

namespace {

using Clock = std::chrono::steady_clock;

inline void burn(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

}  // namespace

int main() {
  unsigned hc = std::thread::hardware_concurrency();

  size_t N = hc ? static_cast<size_t>(hc) * 4u : 32u;
  if(N < 16u) {
    N = 16u;
  }
  if(N > 64u) {
    N = 64u;
  }

  constexpr int MAX_ROUNDS = 20000;
  const auto overall_deadline = Clock::now() + std::chrono::seconds(20);
  const auto per_round_timeout = std::chrono::seconds(4);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> published {0};
  std::atomic<int> round_begin {0};
  std::atomic<int> prep_go {0};
  std::atomic<int> ready_count {0};
  std::atomic<int> ack_count {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t id = 0; id < N; ++id) {
    threads.emplace_back([&, id] {
      int r = 1;

      while(true) {
        while(!stop.load(std::memory_order_acquire) &&
              round_begin.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        bool announced = false;

        while(published.load(std::memory_order_relaxed) < r) {
          if(!announced) {
            ready_count.fetch_add(1, std::memory_order_release);
            announced = true;

            while(!stop.load(std::memory_order_acquire) &&
                  prep_go.load(std::memory_order_acquire) < r) {
              burn(64);
              if(((static_cast<unsigned>(id) + static_cast<unsigned>(r)) & 7u) == 0u) {
                std::this_thread::yield();
              }
            }

            if(stop.load(std::memory_order_acquire)) {
              return;
            }
          }

          unsigned pre_jitter =
            16u + ((static_cast<unsigned>(id) * 13u + static_cast<unsigned>(r) * 7u) & 127u);
          burn(pre_jitter);

          notifier.prepare_wait(id);

          // Widen the intended race window: the waiter has published its
          // pre-wait state but has not yet performed the required second
          // predicate check.
          unsigned post_prepare_delay =
            512u + ((static_cast<unsigned>(id) * 17u + static_cast<unsigned>(r) * 31u) & 2047u);
          burn(post_prepare_delay);

          if(((static_cast<unsigned>(id) ^ static_cast<unsigned>(r)) & 31u) == 0u) {
            std::this_thread::yield();
          }

          if(published.load(std::memory_order_relaxed) >= r) {
            notifier.cancel_wait(id);
          }
          else {
            notifier.commit_wait(id);
          }
        }

        if(published.load(std::memory_order_relaxed) > r) {
          fail("round advanced before all waiters acknowledged the previous predicate");
        }

        ack_count.fetch_add(1, std::memory_order_acq_rel);
        ++r;
      }
    });
  }

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(Clock::now() >= overall_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    ready_count.store(0, std::memory_order_relaxed);
    ack_count.store(0, std::memory_order_relaxed);
    prep_go.store(0, std::memory_order_relaxed);

    round_begin.store(r, std::memory_order_release);

    auto deadline = Clock::now() + per_round_timeout;

    while(ready_count.load(std::memory_order_acquire) < static_cast<int>(N)) {
      if(Clock::now() >= deadline) {
        fail("workers did not reach the two-phase wait protocol in time");
      }
      std::this_thread::yield();
    }

    prep_go.store(r, std::memory_order_release);

    switch(r & 7) {
      case 0:
        break;
      case 1:
        burn(128);
        break;
      case 2:
        burn(1024);
        break;
      case 3:
        std::this_thread::yield();
        break;
      case 4:
        burn(4096);
        break;
      case 5:
        std::this_thread::sleep_for(std::chrono::microseconds(1));
        break;
      case 6:
        std::this_thread::yield();
        burn(512);
        break;
      default:
        burn(8192);
        break;
    }

    published.store(r, std::memory_order_relaxed);
    notifier.notify_all();

    deadline = Clock::now() + per_round_timeout;
    auto next_waiter_check = Clock::now() + std::chrono::milliseconds(50);

    while(ack_count.load(std::memory_order_acquire) < static_cast<int>(N)) {
      auto now = Clock::now();

      if(now >= next_waiter_check) {
        if(notifier.num_waiters() != 0) {
          fail("lost wakeup: waiter is parked after notify_all with predicate true");
        }
        next_waiter_check = now + std::chrono::milliseconds(50);
      }

      if(now >= deadline) {
        fail("round did not complete after notify_all");
      }

      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter remained parked after all acknowledgements");
    }
  }

  stop.store(true, std::memory_order_release);
  round_begin.store(MAX_ROUNDS + 1, std::memory_order_release);
  prep_go.store(MAX_ROUNDS + 1, std::memory_order_release);
  published.store(MAX_ROUNDS + 1, std::memory_order_relaxed);
  notifier.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

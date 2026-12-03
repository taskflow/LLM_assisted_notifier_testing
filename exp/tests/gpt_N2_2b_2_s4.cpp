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

static inline void burn(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    if((i & 31u) == 0u) {
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }
  }
}

int main() {

  using clock = std::chrono::steady_clock;

  unsigned hc = std::thread::hardware_concurrency();
  size_t N = hc ? static_cast<size_t>(hc) * 4u : 32u;
  if(N < 16u) {
    N = 16u;
  }
  if(N > 64u) {
    N = 64u;
  }

  constexpr int MAX_ROUNDS = 100000;

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> round_no {0};
  std::atomic<int> go_round {0};
  std::atomic<int> generation {0};
  std::atomic<int> arrived {0};
  std::atomic<int> done {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> workers;
  workers.reserve(N);

  for(size_t id = 0; id < N; ++id) {
    workers.emplace_back([&, id] {
      int last = 0;
      unsigned spin = 0;

      for(;;) {
        int r = round_no.load(std::memory_order_acquire);

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        if(r == last) {
          if((++spin & 255u) == 0u) {
            std::this_thread::yield();
          }
          continue;
        }

        arrived.fetch_add(1, std::memory_order_acq_rel);

        while(go_round.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          if((++spin & 255u) == 0u) {
            std::this_thread::yield();
          }
        }

        unsigned pre_jitter =
          ((static_cast<unsigned>(r) * 1103515245u + static_cast<unsigned>(id) * 12345u) >> 16) & 63u;
        burn(pre_jitter);

        for(;;) {
          if(generation.load(std::memory_order_seq_cst) >= r) {
            break;
          }

          notifier.prepare_wait(id);

          unsigned mid_jitter =
            (static_cast<unsigned>(r) * 33u + static_cast<unsigned>(id) * 17u) & 127u;
          burn(mid_jitter);

          if(((static_cast<unsigned>(r) + static_cast<unsigned>(id)) & 15u) == 0u) {
            std::this_thread::yield();
          }

          if(generation.load(std::memory_order_seq_cst) >= r) {
            notifier.cancel_wait(id);
            break;
          }

          notifier.commit_wait(id);
        }

        done.fetch_add(1, std::memory_order_acq_rel);
        last = r;
      }
    });
  }

  const auto deadline = clock::now() + std::chrono::seconds(22);
  int completed_rounds = 0;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    if(clock::now() >= deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    arrived.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    round_no.store(r, std::memory_order_release);

    while(arrived.load(std::memory_order_acquire) < static_cast<int>(N)) {
      if(clock::now() >= deadline) {
        stop.store(true, std::memory_order_release);
        round_no.store(r + 1, std::memory_order_release);
        go_round.store(r + 1, std::memory_order_release);
        for(auto& t : workers) {
          t.join();
        }
        std::fprintf(stderr, "completed %d rounds with %zu waiters\n", completed_rounds, N);
        return 0;
      }
      std::this_thread::yield();
    }

    go_round.store(r, std::memory_order_release);

    switch(r & 7) {
      case 0:
        break;
      case 1:
        burn(80);
        break;
      case 2:
        burn(300);
        break;
      case 3:
        std::this_thread::yield();
        break;
      case 4:
        burn(40);
        std::this_thread::yield();
        break;
      case 5:
        burn(700);
        break;
      case 6:
        std::this_thread::yield();
        burn(120);
        break;
      default:
        burn(20);
        break;
    }

    generation.store(r, std::memory_order_seq_cst);
    notifier.notify_all();

    const auto notified_at = clock::now();
    int stuck_samples = 0;

    while(done.load(std::memory_order_acquire) < static_cast<int>(N)) {
      auto now = clock::now();

      if(now - notified_at > std::chrono::milliseconds(5)) {
        size_t nw = notifier.num_waiters();

        if(nw != 0u) {
          ++stuck_samples;
          if(stuck_samples >= 5) {
            fail("committed waiter remained asleep after predicate=true and notify_all");
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        else {
          stuck_samples = 0;
          std::this_thread::yield();
        }
      }
      else {
        std::this_thread::yield();
      }

      if(now - notified_at > std::chrono::seconds(2)) {
        if(notifier.num_waiters() != 0u) {
          fail("waiter still parked two seconds after notify_all");
        }
        notifier.notify_all();
      }
    }

    completed_rounds = r;
  }

  stop.store(true, std::memory_order_release);
  round_no.store(MAX_ROUNDS + 1, std::memory_order_release);
  go_round.store(MAX_ROUNDS + 1, std::memory_order_release);

  for(auto& t : workers) {
    t.join();
  }

  std::fprintf(stderr, "completed %d rounds with %zu waiters\n", completed_rounds, N);
  return 0;
}

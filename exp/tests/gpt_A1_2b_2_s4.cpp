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

constexpr int MAX_ROUNDS = 20000;

inline void burn(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

inline void polite_spin(unsigned& spins) {
  ++spins;
  if((spins & 0x3ffu) == 0) {
    std::this_thread::yield();
  }
  else {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

int choose_waiters() {
  unsigned hc = std::thread::hardware_concurrency();
  int n = hc ? static_cast<int>(hc * 2) : 16;
  if(n < 8) {
    n = 8;
  }
  if(n > 64) {
    n = 64;
  }
  return n;
}

}  // namespace

int main() {

  const int W = choose_waiters();

  tf::AtomicNotifier notifier(static_cast<size_t>(W));

  std::atomic<int> phase{0};
  std::atomic<int> start_round{0};
  std::atomic<int> fire_round{0};
  std::atomic<int> ready{0};
  std::atomic<int> ack{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(W));

  for(int id = 0; id < W; ++id) {
    threads.emplace_back([&, id] {
      for(int r = 1; r <= MAX_ROUNDS; ++r) {

        unsigned spins = 0;
        while(!stop.load(std::memory_order_relaxed) &&
              start_round.load(std::memory_order_relaxed) < r) {
          polite_spin(spins);
        }

        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        if(phase.load(std::memory_order_relaxed) >= r) {
          ack.fetch_add(1, std::memory_order_relaxed);
          continue;
        }

        ready.fetch_add(1, std::memory_order_relaxed);

        spins = 0;
        while(!stop.load(std::memory_order_relaxed) &&
              fire_round.load(std::memory_order_relaxed) < r) {
          polite_spin(spins);
        }

        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        if(phase.load(std::memory_order_relaxed) >= r) {
          ack.fetch_add(1, std::memory_order_relaxed);
          continue;
        }

        notifier.prepare_wait(static_cast<size_t>(id));

        burn(static_cast<unsigned>((r * 17 + id * 29) & 63));

        if(((r + id) & 127) == 0) {
          std::this_thread::yield();
        }

        if(phase.load(std::memory_order_relaxed) >= r) {
          notifier.cancel_wait(static_cast<size_t>(id));
          ack.fetch_add(1, std::memory_order_relaxed);
          continue;
        }

        notifier.commit_wait(static_cast<size_t>(id));

        for(unsigned k = 0; k < 10000; ++k) {
          if(phase.load(std::memory_order_relaxed) >= r) {
            break;
          }
          if((k & 255u) == 255u) {
            std::this_thread::yield();
          }
          else {
            std::atomic_signal_fence(std::memory_order_seq_cst);
          }
        }

        if(phase.load(std::memory_order_relaxed) < r) {
          fail("waiter woke but predicate was still false");
        }

        ack.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  const auto test_begin = std::chrono::steady_clock::now();
  const auto soft_deadline = test_begin + std::chrono::seconds(16);
  const auto lost_timeout = std::chrono::seconds(6);

  auto stop_and_join = [&] {
    stop.store(true, std::memory_order_relaxed);
    phase.store(MAX_ROUNDS + 1, std::memory_order_relaxed);
    fire_round.store(MAX_ROUNDS + 1, std::memory_order_relaxed);
    start_round.store(MAX_ROUNDS + 1, std::memory_order_relaxed);
    notifier.notify_all();

    for(auto& t : threads) {
      if(t.joinable()) {
        t.join();
      }
    }
  };

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    if(std::chrono::steady_clock::now() >= soft_deadline) {
      stop_and_join();
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    ready.store(0, std::memory_order_relaxed);
    ack.store(0, std::memory_order_relaxed);

    start_round.store(r, std::memory_order_relaxed);

    unsigned spins = 0;
    while(ready.load(std::memory_order_relaxed) < W) {
      if(std::chrono::steady_clock::now() >= soft_deadline) {
        stop_and_join();
        return 0;
      }
      polite_spin(spins);
    }

    fire_round.store(r, std::memory_order_relaxed);

    unsigned jitter = static_cast<unsigned>((r * 1103515245u + 12345u) >> 20) & 2047u;
    burn(jitter);

    if((r & 15) == 0) {
      std::this_thread::yield();
    }

    phase.store(r, std::memory_order_relaxed);
    notifier.notify_all();

    const auto notified_at = std::chrono::steady_clock::now();
    spins = 0;

    while(ack.load(std::memory_order_relaxed) < W) {
      const auto now = std::chrono::steady_clock::now();

      if(now - notified_at > lost_timeout) {
        if(notifier.num_waiters() > 0) {
          fail("waiter remained registered after predicate=true and notify_all");
        }
        fail("not all waiters completed after predicate=true and notify_all");
      }

      polite_spin(spins);
    }
  }

  stop_and_join();
  return 0;
}

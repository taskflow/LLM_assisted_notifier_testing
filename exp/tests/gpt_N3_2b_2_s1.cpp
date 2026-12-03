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

static inline void spin_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

int main() {
  using clock = std::chrono::steady_clock;

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 16;
  }

  size_t W = static_cast<size_t>(hc) * 4;
  if(W < 16) {
    W = 16;
  }
  if(W > 128) {
    W = 128;
  }

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> current_round {0};
  std::atomic<int> fire_round {0};
  std::atomic<int> arrived {0};
  std::atomic<int> done {0};
  std::atomic<int> credits {0};
  std::atomic<bool> stop {false};

  auto take_credit = [&]() -> bool {
    int c = credits.load(std::memory_order_seq_cst);
    while(c > 0) {
      if(credits.compare_exchange_weak(
           c, c - 1,
           std::memory_order_seq_cst,
           std::memory_order_seq_cst)) {
        return true;
      }
    }
    return false;
  };

  std::vector<std::thread> workers;
  workers.reserve(W);

  for(size_t id = 0; id < W; ++id) {
    workers.emplace_back([&, id] {
      int seen = 0;

      while(!stop.load(std::memory_order_acquire)) {
        int r = current_round.load(std::memory_order_acquire);
        while(r == seen && !stop.load(std::memory_order_acquire)) {
          std::this_thread::yield();
          r = current_round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        seen = r;

        if(credits.load(std::memory_order_seq_cst) != 0) {
          fail("credit leaked into the start of a round");
        }

        arrived.fetch_add(1, std::memory_order_acq_rel);

        while(fire_round.load(std::memory_order_acquire) != r &&
              !stop.load(std::memory_order_acquire)) {
          spin_delay(64);
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          break;
        }

        for(;;) {
          if(take_credit()) {
            break;
          }

          notifier.prepare_wait(id);

          unsigned mix =
            static_cast<unsigned>(id * 1103515245u) ^
            static_cast<unsigned>(r * 12345u);

          if((mix & 15u) == 0u) {
            std::this_thread::yield();
          }
          else {
            spin_delay(mix & 63u);
          }

          if(take_credit()) {
            notifier.cancel_wait(id);
            break;
          }

          notifier.commit_wait(id);
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto start = clock::now();
  const auto end_time = start + std::chrono::seconds(22);
  const int max_rounds = 200000;

  for(int r = 1; r <= max_rounds; ++r) {
    if(clock::now() >= end_time) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    credits.store(0, std::memory_order_seq_cst);
    arrived.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    current_round.store(r, std::memory_order_release);

    while(arrived.load(std::memory_order_acquire) < static_cast<int>(W)) {
      if(clock::now() >= end_time) {
        stop.store(true, std::memory_order_release);
        fire_round.store(r, std::memory_order_release);
        current_round.store(r + 1, std::memory_order_release);
        for(auto& t : workers) {
          t.join();
        }
        return 0;
      }
      std::this_thread::yield();
    }

    fire_round.store(r, std::memory_order_release);

    switch(r % 12) {
      case 0:
        break;
      case 1:
        spin_delay(64);
        break;
      case 2:
        spin_delay(512);
        break;
      case 3:
        std::this_thread::yield();
        break;
      case 4:
        std::this_thread::yield();
        std::this_thread::yield();
        break;
      case 5:
        std::this_thread::sleep_for(std::chrono::microseconds(1));
        break;
      case 6:
        std::this_thread::sleep_for(std::chrono::microseconds(3));
        break;
      case 7:
        std::this_thread::sleep_for(std::chrono::microseconds(10));
        break;
      case 8:
        spin_delay(2048);
        break;
      case 9:
        std::this_thread::sleep_for(std::chrono::microseconds(30));
        break;
      case 10:
        spin_delay(16);
        break;
      default:
        std::this_thread::yield();
        spin_delay(128);
        break;
    }

    credits.store(static_cast<int>(W), std::memory_order_seq_cst);

    for(size_t i = 0; i < W; ++i) {
      notifier.notify_one();

      if((r & 3) == 1 && (i & 7) == 0) {
        std::this_thread::yield();
      }
      else if((r & 7) == 2 && (i & 15) == 0) {
        spin_delay(128);
      }
    }

    const auto round_deadline = clock::now() + std::chrono::milliseconds(150);

    while(done.load(std::memory_order_acquire) < static_cast<int>(W)) {
      int c = credits.load(std::memory_order_seq_cst);
      size_t nw = notifier.num_waiters();

      if(c > 0 && nw > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));

        c = credits.load(std::memory_order_seq_cst);
        nw = notifier.num_waiters();

        if(c > 0 && nw > 0 &&
           done.load(std::memory_order_acquire) < static_cast<int>(W)) {
          std::fprintf(
            stderr,
            "round=%d credits=%d committed_waiters=%zu done=%d of %zu\n",
            r,
            c,
            nw,
            done.load(std::memory_order_acquire),
            W
          );
          fail("committed waiter slept while predicate was true after notification");
        }
      }

      if(clock::now() >= round_deadline) {
        notifier.notify_all();

        const auto rescue_deadline = clock::now() + std::chrono::milliseconds(500);
        while(done.load(std::memory_order_acquire) < static_cast<int>(W) &&
              clock::now() < rescue_deadline) {
          std::this_thread::yield();
        }

        if(done.load(std::memory_order_acquire) < static_cast<int>(W)) {
          std::fprintf(
            stderr,
            "round=%d credits=%d committed_waiters=%zu done=%d of %zu\n",
            r,
            credits.load(std::memory_order_seq_cst),
            notifier.num_waiters(),
            done.load(std::memory_order_acquire),
            W
          );
          fail("waiters did not finish even after rescue notification");
        }

        break;
      }

      std::this_thread::yield();
    }

    if(credits.load(std::memory_order_seq_cst) != 0) {
      std::fprintf(
        stderr,
        "round=%d leftover_credits=%d done=%d of %zu\n",
        r,
        credits.load(std::memory_order_seq_cst),
        done.load(std::memory_order_acquire),
        W
      );
      fail("round completed without consuming all credits");
    }
  }

  stop.store(true, std::memory_order_release);
  current_round.fetch_add(1, std::memory_order_release);
  fire_round.fetch_add(1, std::memory_order_release);

  for(auto& t : workers) {
    t.join();
  }

  return 0;
}

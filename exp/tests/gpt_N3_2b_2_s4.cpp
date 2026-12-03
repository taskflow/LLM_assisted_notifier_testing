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
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

int main() {

  const unsigned hc = std::thread::hardware_concurrency();
  size_t W = hc ? static_cast<size_t>(hc) * 4u : 64u;
  if(W < 32u) {
    W = 32u;
  }
  if(W > 128u) {
    W = 128u;
  }

  constexpr int MAX_ROUNDS = 1000000;
  const auto test_start = std::chrono::steady_clock::now();
  const auto start_new_round_budget = std::chrono::seconds(21);
  const auto per_round_timeout = std::chrono::seconds(2);

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> phase {-1};
  std::atomic<int> fire  {-1};
  std::atomic<int> ready {0};
  std::atomic<int> done  {0};
  std::atomic<bool> predicate {false};

  std::vector<std::thread> threads;
  threads.reserve(W);

  for(size_t id = 0; id < W; ++id) {
    threads.emplace_back([&, id] {

      for(int r = 0; r < MAX_ROUNDS; ++r) {

        int p;
        unsigned spins = 0;
        while((p = phase.load(std::memory_order_acquire)) < r) {
          if((++spins & 0x3ffu) == 0u) {
            std::this_thread::yield();
          }
        }
        if(p != r) {
          return;
        }

        if(predicate.load(std::memory_order_seq_cst)) {
          fail("predicate was already true at the start of a round");
        }

        ready.fetch_add(1, std::memory_order_acq_rel);

        int f;
        spins = 0;
        while((f = fire.load(std::memory_order_acquire)) < r) {
          if(phase.load(std::memory_order_acquire) != r) {
            return;
          }
          if((++spins & 0x3ffu) == 0u) {
            std::this_thread::yield();
          }
        }
        if(f != r) {
          return;
        }

        // Normal event-count style wait protocol.
        if(predicate.load(std::memory_order_seq_cst)) {
          done.fetch_add(1, std::memory_order_acq_rel);
          continue;
        }

        // Enlarge and randomize the critical interval after the failed
        // predicate check but before publishing the pre-wait state.
        unsigned j1 = (
          static_cast<unsigned>(r) * 1103515245u ^
          static_cast<unsigned>(id) * 2654435761u
        ) & 255u;
        burn(j1);
        if((j1 & 63u) == 0u) {
          std::this_thread::yield();
        }

        notifier.prepare_wait(id);

        // Also vary the time spent in the pre-wait state before the recheck.
        unsigned j2 = (
          static_cast<unsigned>(r + 17) * 2246822519u ^
          static_cast<unsigned>(id + 3) * 3266489917u
        ) & 127u;
        burn(j2);
        if((j2 & 31u) == 0u) {
          std::this_thread::yield();
        }

        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(id);
          done.fetch_add(1, std::memory_order_acq_rel);
          continue;
        }

        notifier.commit_wait(id);

        if(!predicate.load(std::memory_order_seq_cst)) {
          fail("wait returned while predicate was false");
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  int completed_rounds = 0;

  for(int r = 0; r < MAX_ROUNDS; ++r) {

    if(std::chrono::steady_clock::now() - test_start > start_new_round_budget) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    predicate.store(false, std::memory_order_seq_cst);
    ready.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    phase.store(r, std::memory_order_release);

    while(ready.load(std::memory_order_acquire) < static_cast<int>(W)) {
      std::this_thread::yield();
    }

    fire.store(r, std::memory_order_release);

    // Vary notifier timing relative to the waiter herd.  Some rounds notify
    // almost immediately; others give waiters time to reach prepare_wait or
    // commit_wait.  This sweeps the lost-wakeup race window repeatedly.
    switch(r % 12) {
      case 0:
        break;
      case 1:
        burn(64);
        break;
      case 2:
        burn(256);
        break;
      case 3:
        burn(1024);
        break;
      case 4:
        std::this_thread::yield();
        break;
      case 5:
        burn(2048);
        std::this_thread::yield();
        break;
      case 6:
        std::this_thread::sleep_for(std::chrono::nanoseconds(1));
        break;
      case 7:
        std::this_thread::sleep_for(std::chrono::microseconds(1));
        break;
      case 8:
        burn(4096);
        break;
      case 9:
        std::this_thread::yield();
        burn(512);
        break;
      case 10:
        burn(8192);
        break;
      default:
        std::this_thread::sleep_for(std::chrono::microseconds(2));
        break;
    }

    predicate.store(true, std::memory_order_seq_cst);
    notifier.notify_all();

    const auto deadline = std::chrono::steady_clock::now() + per_round_timeout;

    for(;;) {
      int d = done.load(std::memory_order_acquire);
      if(d == static_cast<int>(W)) {
        break;
      }

      if(std::chrono::steady_clock::now() > deadline) {
        static char msg[256];
        std::snprintf(
          msg,
          sizeof(msg),
          "round %d timed out after notify_all: done=%d/%zu num_waiters=%zu",
          r,
          d,
          W,
          notifier.num_waiters()
        );
        fail(msg);
      }

      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    ++completed_rounds;
  }

  phase.store(MAX_ROUNDS, std::memory_order_release);
  fire.store(MAX_ROUNDS, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "completed %d rounds with %zu waiters\n", completed_rounds, W);
  return 0;
}

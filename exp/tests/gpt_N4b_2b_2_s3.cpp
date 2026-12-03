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

  constexpr int ROUNDS = 3000;

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  size_t N = static_cast<size_t>(hc) * 4;
  if(N < 16) {
    N = 16;
  }
  if(N > 64) {
    N = 64;
  }

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> generation{0};

  std::vector<std::atomic<int>> ready(ROUNDS + 1);
  std::vector<std::atomic<int>> ack(ROUNDS + 1);

  for(int r = 0; r <= ROUNDS; ++r) {
    ready[r].store(0, std::memory_order_relaxed);
    ack[r].store(0, std::memory_order_relaxed);
  }

  std::vector<std::thread> workers;
  workers.reserve(N);

  for(size_t wid = 0; wid < N; ++wid) {
    workers.emplace_back([&, wid] {
      for(int r = 1; r <= ROUNDS; ++r) {

        // The main thread must not publish this round until every worker has
        // first observed the old generation.
        if(generation.load(std::memory_order_seq_cst) >= r) {
          fail("test synchronization error: generation advanced before waiter reached round");
        }

        ready[r].fetch_add(1, std::memory_order_seq_cst);

        // Release all waiters at once.  The main thread is also waiting on the
        // same counter, so notification races with a wave of prepare_wait calls.
        while(ready[r].load(std::memory_order_seq_cst) < static_cast<int>(N)) {
          std::this_thread::yield();
        }

        // Deterministic timing noise: some waiters prepare immediately, while
        // others yield or spin briefly.  This spreads them across the precise
        // window where the notifier's state update and predicate publication
        // must not miss each other.
        unsigned x = static_cast<unsigned>(
          (wid + 1) * 1103515245u + static_cast<unsigned>(r) * 12345u
        );

        if((x & 3u) == 1u) {
          std::this_thread::yield();
        }
        else if((x & 3u) == 2u) {
          for(unsigned k = 0; k < ((x >> 8) & 63u); ++k) {
            std::atomic_signal_fence(std::memory_order_seq_cst);
          }
        }
        else if((x & 3u) == 3u) {
          std::this_thread::yield();
          for(unsigned k = 0; k < ((x >> 10) & 31u); ++k) {
            std::atomic_signal_fence(std::memory_order_seq_cst);
          }
        }

        notifier.prepare_wait(wid);

        if(generation.load(std::memory_order_seq_cst) >= r) {
          notifier.cancel_wait(wid);
        }
        else {
          notifier.commit_wait(wid);

          // commit_wait should only return after this round's notification has
          // made the predicate true.  A return while the predicate is still
          // false is also incorrect behavior.
          if(generation.load(std::memory_order_seq_cst) < r) {
            std::fprintf(
              stderr,
              "wid=%zu round=%d generation=%d\n",
              wid,
              r,
              generation.load(std::memory_order_seq_cst)
            );
            fail("commit_wait returned while predicate was still false");
          }
        }

        ack[r].fetch_add(1, std::memory_order_seq_cst);
      }
    });
  }

  for(int r = 1; r <= ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);

    auto ready_start = clock::now();

    while(ready[r].load(std::memory_order_seq_cst) < static_cast<int>(N)) {
      if(clock::now() - ready_start > std::chrono::seconds(4)) {
        std::fprintf(
          stderr,
          "round=%d ready=%d expected=%zu\n",
          r,
          ready[r].load(std::memory_order_seq_cst),
          N
        );
        fail("workers did not reach the wait point");
      }
      std::this_thread::yield();
    }

    // Vary the notifier-side timing too.  Most rounds notify immediately after
    // the barrier, but a few yield or spin so different committed/prewait mixes
    // are exercised.
    if((r & 7) == 0) {
      std::this_thread::yield();
    }
    else if((r & 7) == 1) {
      for(unsigned k = 0; k < 128; ++k) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
    }

    generation.store(r, std::memory_order_seq_cst);
    notifier.notify_all();

    auto notify_time = clock::now();

    while(ack[r].load(std::memory_order_seq_cst) < static_cast<int>(N)) {
      if(clock::now() - notify_time > std::chrono::seconds(4)) {
        std::fprintf(
          stderr,
          "round=%d ack=%d expected=%zu generation=%d num_waiters=%zu\n",
          r,
          ack[r].load(std::memory_order_seq_cst),
          N,
          generation.load(std::memory_order_seq_cst),
          notifier.num_waiters()
        );
        fail("lost wakeup: not all waiters observed the notified predicate");
      }
      std::this_thread::yield();
    }
  }

  for(auto& t : workers) {
    t.join();
  }

  return 0;
}

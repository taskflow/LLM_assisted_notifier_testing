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

static inline void small_jitter(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if((i & 127u) == 127u) {
      std::this_thread::yield();
    }
  }
}

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  int N = static_cast<int>(hc * 2);
  if(N < 4) {
    N = 4;
  }
  if(N > 16) {
    N = 16;
  }

  constexpr int MAX_ROUNDS = 100000;
  const auto global_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);

  tf::NonblockingNotifier notifier(static_cast<size_t>(N));

  std::atomic<bool> predicate {false};
  std::atomic<bool> stop {false};

  std::atomic<int> current_round {-1};
  std::atomic<int> ready {0};
  std::atomic<int> done {0};
  std::atomic<int> notified {0};
  std::atomic<int> published_round {-1};

  std::vector<std::thread> waiters;
  std::vector<std::thread> notifiers;
  waiters.reserve(static_cast<size_t>(N));
  notifiers.reserve(static_cast<size_t>(N));

  for(int wid = 0; wid < N; ++wid) {
    waiters.emplace_back([&, wid] {
      for(int round = 0; ; ++round) {
        while(current_round.load(std::memory_order_acquire) != round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(predicate.load(std::memory_order_seq_cst)) {
          fail("predicate was true at the start of a round");
        }

        notifier.prepare_wait(static_cast<size_t>(wid));

        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(static_cast<size_t>(wid));
          fail("predicate became true before all waiters completed prepare_wait");
        }

        ready.fetch_add(1, std::memory_order_acq_rel);

        // Barrier among waiters/notifiers, but deliberately no signal from the
        // notifying side to the waiting side after publication.  Once the last
        // waiter reaches this point, waiters race into commit_wait while
        // notifiers race into notify_one.
        while(ready.load(std::memory_order_acquire) < N) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        unsigned d =
          static_cast<unsigned>((round * 1103515245u + wid * 12345u + 6789u) & 511u);
        if(((round + wid) & 7) == 0) {
          std::this_thread::yield();
        }
        small_jitter(d);

        notifier.commit_wait(static_cast<size_t>(wid));

        if(!predicate.load(std::memory_order_seq_cst)) {
          fail("commit_wait returned before the predicate was published");
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  for(int nid = 0; nid < N; ++nid) {
    notifiers.emplace_back([&, nid] {
      for(int round = 0; ; ++round) {
        while(current_round.load(std::memory_order_acquire) != round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        while(ready.load(std::memory_order_acquire) < N) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(nid == 0) {
          unsigned d =
            static_cast<unsigned>((round * 1664525u + 1013904223u) & 255u);
          small_jitter(d);
          predicate.store(true, std::memory_order_seq_cst);
          published_round.store(round, std::memory_order_release);
        }
        else {
          while(published_round.load(std::memory_order_acquire) != round) {
            if(stop.load(std::memory_order_acquire)) {
              return;
            }
            std::this_thread::yield();
          }
        }

        unsigned d =
          static_cast<unsigned>((round * 22695477u + nid * 1009u + 17u) & 255u);
        if(((round ^ nid) & 3) == 0) {
          std::this_thread::yield();
        }
        small_jitter(d);

        notifier.notify_one();
        notified.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  int round = 0;

  for(; round < MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    predicate.store(false, std::memory_order_seq_cst);
    ready.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);
    notified.store(0, std::memory_order_release);
    published_round.store(-1, std::memory_order_release);

    current_round.store(round, std::memory_order_release);

    const auto round_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);

    while(done.load(std::memory_order_acquire) < N) {
      if(std::chrono::steady_clock::now() >= round_deadline) {
        int r = ready.load(std::memory_order_acquire);
        int d = done.load(std::memory_order_acquire);
        int n = notified.load(std::memory_order_acquire);
        std::fprintf(
          stderr,
          "state at timeout: ready=%d done=%d notified=%d num_waiters=%zu\n",
          r,
          d,
          n,
          notifier.num_waiters()
        );
        fail("one or more waiters failed to return after concurrent notify_one/commit_wait");
      }
      std::this_thread::yield();
    }

    while(notified.load(std::memory_order_acquire) < N) {
      if(std::chrono::steady_clock::now() >= round_deadline) {
        fail("one or more notifier threads failed to complete notify_one");
      }
      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier retained a committed waiter after all waiters returned");
    }
  }

  stop.store(true, std::memory_order_release);
  current_round.store(2147483647, std::memory_order_release);

  for(auto& t : notifiers) {
    t.join();
  }
  for(auto& t : waiters) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier retained a waiter at shutdown");
  }

  return 0;
}

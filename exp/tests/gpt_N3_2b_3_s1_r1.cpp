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

static inline void jitter(unsigned x) {
  // The previous test serialized notify_one before commit_wait was allowed to
  // run, so it only exercised the pre-waiter epoch path.  This delay spread is
  // intentionally tiny and varied: some threads race immediately, some yield,
  // and some spin briefly, increasing the chance that notify_one overlaps the
  // commit_wait push/park window.
  switch(x & 7u) {
    case 0:
      return;
    case 1:
      std::this_thread::yield();
      return;
    case 2:
      std::this_thread::yield();
      std::this_thread::yield();
      return;
    default:
      break;
  }

  unsigned spins = ((x >> 3u) & 511u) + 1u;
  for(unsigned i = 0; i < spins; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }

  if(x & 0x1000u) {
    std::this_thread::yield();
  }
}

int main() {
  using clock = std::chrono::steady_clock;

  constexpr int MAX_ROUNDS = 20000;
  constexpr auto PER_ROUND_TIMEOUT = std::chrono::seconds(3);
  const auto global_deadline = clock::now() + std::chrono::seconds(21);

  unsigned hc = std::thread::hardware_concurrency();
  int W = hc ? static_cast<int>(hc) * 4 : 32;
  if(W < 32) {
    W = 32;
  }
  if(W > 64) {
    W = 64;
  }

  tf::NonblockingNotifier notifier(static_cast<size_t>(W));

  std::atomic<bool> stop {false};
  std::atomic<int> start_round {-1};
  std::atomic<int> release_round {-1};
  std::atomic<int> notify_round {-1};

  std::atomic<int> prepared {0};
  std::atomic<int> completed {0};
  std::atomic<int> notified {0};

  std::vector<std::thread> waiters;
  std::vector<std::thread> notifiers;
  waiters.reserve(static_cast<size_t>(W));
  notifiers.reserve(static_cast<size_t>(W));

  for(int wid = 0; wid < W; ++wid) {
    waiters.emplace_back([&, wid] {
      int r = 0;
      for(;;) {
        while(start_round.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        notifier.prepare_wait(static_cast<size_t>(wid));
        prepared.fetch_add(1, std::memory_order_acq_rel);

        while(release_round.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        // Force the commit path.  The notification threads race with this call;
        // unlike the old test, notify_one is not completed before commit_wait is
        // allowed to execute.
        jitter(static_cast<unsigned>((r + 1) * 2654435761u + wid * 2246822519u));
        notifier.commit_wait(static_cast<size_t>(wid));

        completed.fetch_add(1, std::memory_order_acq_rel);
        ++r;
      }
    });
  }

  for(int nid = 0; nid < W; ++nid) {
    notifiers.emplace_back([&, nid] {
      int r = 0;
      for(;;) {
        while(notify_round.load(std::memory_order_acquire) != r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        jitter(static_cast<unsigned>((r + 3) * 1103515245u + nid * 12345u));
        notifier.notify_one();

        notified.fetch_add(1, std::memory_order_acq_rel);
        ++r;
      }
    });
  }

  int rounds_done = 0;

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_release);
    completed.store(0, std::memory_order_release);
    notified.store(0, std::memory_order_release);

    start_round.store(round, std::memory_order_release);

    const auto prepared_deadline = clock::now() + PER_ROUND_TIMEOUT;
    while(prepared.load(std::memory_order_acquire) != W) {
      if(clock::now() >= prepared_deadline) {
        fail("not all waiters reached prepare_wait");
      }
      std::this_thread::yield();
    }

    // Release waiters and notifiers together.  Correct implementations must
    // handle all three possible timings:
    //   * notify_one observes a pre-waiter,
    //   * notify_one observes an already committed waiter,
    //   * notify_one overlaps the narrow push/park handoff in commit_wait.
    release_round.store(round, std::memory_order_release);
    notify_round.store(round, std::memory_order_release);

    const auto done_deadline = clock::now() + PER_ROUND_TIMEOUT;
    for(;;) {
      int c = completed.load(std::memory_order_acquire);
      int n = notified.load(std::memory_order_acquire);

      if(c == W && n == W) {
        break;
      }

      if(clock::now() >= done_deadline) {
        if(c != W) {
          fail("a waiter remained blocked after its matching notify_one");
        }
        fail("a notifier thread did not complete notify_one");
      }

      std::this_thread::yield();
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier retained a waiter after all waiters returned");
    }

    ++rounds_done;
  }

  stop.store(true, std::memory_order_release);
  start_round.store(rounds_done + 1, std::memory_order_release);
  release_round.store(rounds_done + 1, std::memory_order_release);
  notify_round.store(rounds_done + 1, std::memory_order_release);

  for(auto& t : waiters) {
    t.join();
  }
  for(auto& t : notifiers) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier retained a waiter at shutdown");
  }

  return 0;
}

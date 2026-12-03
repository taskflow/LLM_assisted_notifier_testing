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

using clock_type = std::chrono::steady_clock;

void bounded_pause(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

bool wait_until_at_least(
  const std::atomic<int>& value,
  int target,
  clock_type::time_point deadline
) {
  unsigned spins = 0;
  while(value.load(std::memory_order_acquire) < target) {
    if(clock_type::now() >= deadline) {
      return false;
    }
    if(++spins < 512) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  return true;
}

}  // namespace

int main() {
  // Use enough waiters to keep commit_wait and notify_one interleavings active
  // for a while, but not so many that a correct implementation risks timing out.
  constexpr int WAITERS = 64;
  constexpr int NOTIFIERS = 8;
  constexpr int SCANNERS = 4;

  // Extra notify_one calls are intentional.  They are harmless for a correct
  // implementation after all waiters have been released, but they do not rescue
  // the lost-wakeup bug because the buggy waiter has already been removed from
  // the notifier's stack.
  constexpr int NOTIFY_CALLS = WAITERS + 32;

  constexpr int MAX_ROUNDS = 100000;

  tf::NonblockingNotifier notifier(WAITERS);

  std::atomic<int> current_round{-1};
  std::atomic<int> commit_round{-1};
  std::atomic<int> notify_round{-1};

  std::atomic<int> prepared{0};
  std::atomic<int> done{0};
  std::atomic<int> notify_index{0};
  std::atomic<int> notifier_done{0};

  std::atomic<bool> scan_active{false};
  std::atomic<bool> stop{false};

  std::vector<std::thread> waiter_threads;
  waiter_threads.reserve(WAITERS);

  for(int wid = 0; wid < WAITERS; ++wid) {
    waiter_threads.emplace_back([&, wid] {
      for(int r = 0; ; ++r) {
        unsigned spins = 0;
        while(!stop.load(std::memory_order_acquire) &&
              current_round.load(std::memory_order_acquire) < r) {
          if(++spins < 512) {
            std::this_thread::yield();
          }
          else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
          }
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        notifier.prepare_wait(static_cast<size_t>(wid));
        prepared.fetch_add(1, std::memory_order_acq_rel);

        spins = 0;
        while(!stop.load(std::memory_order_acquire) &&
              commit_round.load(std::memory_order_acquire) < r) {
          if(++spins < 512) {
            std::this_thread::yield();
          }
          else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
          }
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // Deliberately vary which prepared waiters race to commit.  Some
        // waiters will be consumed as pre-waiters, while others will publish
        // themselves as committed waiters.  The boundary between these two
        // groups is where the commit-to-park race is most likely.
        unsigned delay =
          static_cast<unsigned>(
            ((r + 1) * 1103515245u + (wid + 17) * 2654435761u) & 0x3ffu
          );

        if((delay & 0x7u) == 0) {
          std::this_thread::yield();
        }
        else {
          bounded_pause(delay);
        }

        notifier.commit_wait(static_cast<size_t>(wid));
        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  std::vector<std::thread> notifier_threads;
  notifier_threads.reserve(NOTIFIERS);

  for(int tid = 0; tid < NOTIFIERS; ++tid) {
    notifier_threads.emplace_back([&, tid] {
      for(int r = 0; ; ++r) {
        unsigned spins = 0;
        while(!stop.load(std::memory_order_acquire) &&
              notify_round.load(std::memory_order_acquire) < r) {
          if(++spins < 512) {
            std::this_thread::yield();
          }
          else {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
          }
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        for(;;) {
          int idx = notify_index.fetch_add(1, std::memory_order_acq_rel);
          if(idx >= NOTIFY_CALLS) {
            break;
          }

          // Spread the notification stream slightly so notify_one calls overlap
          // both pre-wait handling and stack-pop handling.
          unsigned delay =
            static_cast<unsigned>(
              ((r + 3) * 1664525u + (idx + 5) * 1013904223u + tid * 97u) & 0xffu
            );

          if((delay & 0xfu) == 0) {
            std::this_thread::yield();
          }
          else {
            bounded_pause(delay);
          }

          notifier.notify_one();
        }

        notifier_done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  std::vector<std::thread> scanner_threads;
  scanner_threads.reserve(SCANNERS);

  for(int sid = 0; sid < SCANNERS; ++sid) {
    scanner_threads.emplace_back([&, sid] {
      unsigned spins = 0;
      while(!stop.load(std::memory_order_acquire)) {
        if(scan_active.load(std::memory_order_acquire)) {
          // This is not used as an oracle.  It merely creates additional cache
          // traffic on waiter state words, increasing the chance that a notifier
          // observes a committed waiter before that waiter has completed _park().
          (void)notifier.num_waiters();

          if(((++spins + static_cast<unsigned>(sid)) & 0x3fu) == 0) {
            std::this_thread::yield();
          }
        }
        else {
          std::this_thread::yield();
        }
      }
    });
  }

  const auto global_deadline = clock_type::now() + std::chrono::seconds(23);
  int completed = 0;

  for(int r = 0; r < MAX_ROUNDS; ++r) {
    if(clock_type::now() + std::chrono::seconds(4) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);
    notify_index.store(0, std::memory_order_release);
    notifier_done.store(0, std::memory_order_release);
    scan_active.store(false, std::memory_order_release);

    current_round.store(r, std::memory_order_release);

    if(!wait_until_at_least(
         prepared,
         WAITERS,
         clock_type::now() + std::chrono::seconds(3))) {
      fail("not all waiters reached prepare_wait");
    }

    // At this point every waiter is a pre-waiter.  A correct implementation
    // must be able to release all of them with WAITERS notify_one calls,
    // regardless of whether each waiter is still pre-waiting or has already
    // committed to the stack.
    if(notifier.num_waiters() != 0) {
      fail("waiter became committed before commit_wait was released");
    }

    scan_active.store(true, std::memory_order_release);

    commit_round.store(r, std::memory_order_release);

    // Vary the head start given to commit_wait.  Some rounds notify almost
    // immediately; other rounds let several waiters reach the committed stack.
    unsigned coordinator_delay =
      static_cast<unsigned>(((r + 11) * 747796405u) & 0x7ffu);

    if((r & 7) == 0) {
      std::this_thread::yield();
    }
    else {
      bounded_pause(coordinator_delay);
    }

    notify_round.store(r, std::memory_order_release);

    if(!wait_until_at_least(
         done,
         WAITERS,
         clock_type::now() + std::chrono::seconds(3))) {
      fail("not all prepared waiters returned from commit_wait after notifications");
    }

    if(!wait_until_at_least(
         notifier_done,
         NOTIFIERS,
         clock_type::now() + std::chrono::seconds(3))) {
      fail("notifier threads did not finish the round");
    }

    scan_active.store(false, std::memory_order_release);

    if(notifier.num_waiters() != 0) {
      fail("committed waiter remained after all waiters returned");
    }

    ++completed;
  }

  if(completed == 0) {
    fail("test completed no rounds");
  }

  stop.store(true, std::memory_order_release);
  scan_active.store(false, std::memory_order_release);
  current_round.store(1000000000, std::memory_order_release);
  commit_round.store(1000000000, std::memory_order_release);
  notify_round.store(1000000000, std::memory_order_release);

  for(auto& t : waiter_threads) {
    t.join();
  }

  for(auto& t : notifier_threads) {
    t.join();
  }

  for(auto& t : scanner_threads) {
    t.join();
  }

  return 0;
}

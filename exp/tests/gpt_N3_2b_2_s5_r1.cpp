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
  for(unsigned i=0; i<n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

static inline void wait_until_at_least(
  const std::atomic<int>& x,
  int v,
  const std::atomic<bool>& stop
) {
  unsigned spins = 0;
  while(x.load(std::memory_order_acquire) < v) {
    if(stop.load(std::memory_order_relaxed)) {
      return;
    }
    if((++spins & 1023u) == 0u) {
      std::this_thread::yield();
    }
    else {
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }
  }
}

struct alignas(64) Group {
  explicit Group(size_t k) : notifier(new tf::NonblockingNotifier(k)) {}
  ~Group() { delete notifier; }

  std::atomic<int> gen {0};
  tf::NonblockingNotifier* notifier {nullptr};
};

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  // The previous test used one notifier per waiter.  That mostly tests the
  // trivial 0/1-waiter case and avoids the shared-state ticket/epoch races.
  // Use several small shared notifiers instead: each notifier has multiple
  // waiters racing through prepare/cancel/commit while several notifier
  // threads concurrently call notify_one on the same state word.
  const size_t WAITERS_PER_GROUP = 4;

  size_t groups = static_cast<size_t>(hc);
  if(groups < 2u) {
    groups = 2u;
  }
  if(groups > 16u) {
    groups = 16u;
  }

  const size_t total_waiters = groups * WAITERS_PER_GROUP;
  const int MAX_ROUNDS = 200000;

  std::vector<Group*> gs;
  gs.reserve(groups);
  for(size_t g=0; g<groups; ++g) {
    gs.push_back(new Group(WAITERS_PER_GROUP));
  }

  std::atomic<int> phase {0};
  std::atomic<int> gate {0};
  std::atomic<int> mode {0};
  std::atomic<int> arrived {0};
  std::atomic<int> completed {0};
  std::atomic<int> notified {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> threads;
  threads.reserve(total_waiters * 2u);

  for(size_t g=0; g<groups; ++g) {
    for(size_t wid=0; wid<WAITERS_PER_GROUP; ++wid) {
      threads.emplace_back([&, g, wid] {
        for(int r=1; r<=MAX_ROUNDS; ++r) {

          wait_until_at_least(phase, r, stop);
          if(stop.load(std::memory_order_relaxed)) {
            return;
          }

          Group& grp = *gs[g];
          const int m = mode.load(std::memory_order_relaxed);

          // Main does not reset the predicate to false; it advances
          // monotonically.  At the start of round r, it must still be r-1.
          if(grp.gen.load(std::memory_order_relaxed) >= r) {
            fail("predicate advanced before waiter started the round");
          }

          arrived.fetch_add(1, std::memory_order_acq_rel);

          wait_until_at_least(gate, r, stop);
          if(stop.load(std::memory_order_relaxed)) {
            return;
          }

          unsigned j = static_cast<unsigned>(
            ((g + 1u) * 2654435761u) ^
            ((wid + 3u) * 2246822519u) ^
            (static_cast<unsigned>(r) * 3266489917u)
          );

          if(((j >> 3) & 15u) == 0u) {
            std::this_thread::yield();
          }
          burn((j >> 24) & 127u);

          grp.notifier->prepare_wait(wid);

          if(m == 0) {
            // In the racing mode, leave a small variable window between
            // publishing the prewaiter state and re-reading the predicate.
            burn((j >> 16) & 63u);
          }

          if(grp.gen.load(std::memory_order_relaxed) >= r) {
            grp.notifier->cancel_wait(wid);
          }
          else {
            grp.notifier->commit_wait(wid);
          }

          completed.fetch_add(1, std::memory_order_acq_rel);
        }
      });
    }
  }

  for(size_t g=0; g<groups; ++g) {
    for(size_t k=0; k<WAITERS_PER_GROUP; ++k) {
      threads.emplace_back([&, g, k] {
        for(int r=1; r<=MAX_ROUNDS; ++r) {

          wait_until_at_least(phase, r, stop);
          if(stop.load(std::memory_order_relaxed)) {
            return;
          }

          const int m = mode.load(std::memory_order_relaxed);

          wait_until_at_least(gate, r, stop);
          if(stop.load(std::memory_order_relaxed)) {
            return;
          }

          // Stack-mode rounds are driven by main after all waiters have
          // committed.  These helper threads still rendezvous every round so
          // main cannot advance mode/phase while they are lagging behind.
          if(m == 0) {
            unsigned j = static_cast<unsigned>(
              ((g + 5u) * 1597334677u) ^
              ((k + 7u) * 3812015801u) ^
              (static_cast<unsigned>(r) * 958282693u)
            );

            if(((j >> 4) & 15u) == 0u) {
              std::this_thread::yield();
            }
            burn((j >> 25) & 127u);

            gs[g]->gen.store(r, std::memory_order_relaxed);
            gs[g]->notifier->notify_one();
          }

          notified.fetch_add(1, std::memory_order_acq_rel);
        }
      });
    }
  }

  auto wake_and_join = [&] {
    stop.store(true, std::memory_order_relaxed);
    for(auto* grp : gs) {
      grp->gen.store(MAX_ROUNDS + 1, std::memory_order_relaxed);
      grp->notifier->notify_all();
    }
    phase.store(MAX_ROUNDS + 1, std::memory_order_release);
    gate.store(MAX_ROUNDS + 1, std::memory_order_release);

    for(auto& t : threads) {
      t.join();
    }
    for(auto* grp : gs) {
      delete grp;
    }
  };

  const auto global_deadline =
    std::chrono::steady_clock::now() + std::chrono::seconds(22);

  for(int r=1; r<=MAX_ROUNDS; ++r) {

    if(std::chrono::steady_clock::now() >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    // Most rounds race notify_one against prepare_wait.  Periodically force
    // every waiter onto the shared committed stack and then wake the stack.
    const int this_mode = (r % 7 == 0) ? 1 : 0;

    arrived.store(0, std::memory_order_relaxed);
    completed.store(0, std::memory_order_relaxed);
    notified.store(0, std::memory_order_relaxed);
    mode.store(this_mode, std::memory_order_relaxed);

    phase.store(r, std::memory_order_release);

    auto arrive_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(2);

    while(arrived.load(std::memory_order_acquire) < static_cast<int>(total_waiters)) {
      if(std::chrono::steady_clock::now() >= global_deadline) {
        wake_and_join();
        return 0;
      }
      if(std::chrono::steady_clock::now() > arrive_deadline) {
        fail("worker did not reach pre-prepare barrier");
      }
      std::this_thread::yield();
    }

    for(int k=0; k<4; ++k) {
      std::this_thread::yield();
    }

    gate.store(r, std::memory_order_release);

    if(this_mode == 1) {
      auto stack_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(2);

      for(;;) {
        size_t nw = 0;
        for(auto* grp : gs) {
          nw += grp->notifier->num_waiters();
        }

        if(nw == total_waiters) {
          break;
        }

        if(std::chrono::steady_clock::now() > stack_deadline) {
          fail("not all waiters reached the committed waiter stack");
        }

        std::this_thread::yield();
      }

      for(auto* grp : gs) {
        grp->gen.store(r, std::memory_order_relaxed);

        if((r & 14) == 0) {
          grp->notifier->notify_all();
        }
        else {
          for(size_t k=0; k<WAITERS_PER_GROUP; ++k) {
            grp->notifier->notify_one();
          }
        }
      }
    }

    auto round_deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);

    while(
      completed.load(std::memory_order_acquire) < static_cast<int>(total_waiters) ||
      notified.load(std::memory_order_acquire) < static_cast<int>(total_waiters)
    ) {
      if(std::chrono::steady_clock::now() > round_deadline) {
        if(notified.load(std::memory_order_acquire) == static_cast<int>(total_waiters)) {
          fail("lost wakeup: notifications were sent but a waiter did not return");
        }
        fail("round timed out before all notifier helper threads ran");
      }
      std::this_thread::yield();
    }

    for(auto* grp : gs) {
      if(grp->notifier->num_waiters() != 0) {
        fail("round completed but notifier still reports committed waiters");
      }
      if(grp->gen.load(std::memory_order_relaxed) != r) {
        fail("round completed with predicate at the wrong generation");
      }
    }
  }

  wake_and_join();
  return 0;
}

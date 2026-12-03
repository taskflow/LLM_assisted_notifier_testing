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
  if((++spins & 0xffu) == 0u) {
    std::this_thread::yield();
  }
  else {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

}  // namespace

int main() {

  const unsigned hc0 = std::thread::hardware_concurrency();
  const unsigned hc = hc0 ? hc0 : 8u;

  // Oversubscribe moderately to create many concurrent pre-waiters and to
  // stretch the race window, but cap the count so a correct implementation is
  // not punished on small or loaded machines.
  size_t W = static_cast<size_t>(hc) * 4u;
  if(W < 8u) {
    W = 8u;
  }
  if(W > 64u) {
    W = 64u;
  }

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> phase {0};
  std::atomic<int> go {0};
  std::atomic<int> predicate {0};
  std::atomic<unsigned> arrived {0};
  std::atomic<unsigned> done {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> threads;
  threads.reserve(W);

  for(size_t id = 0; id < W; ++id) {
    threads.emplace_back([&, id] {
      for(int r = 1; r <= MAX_ROUNDS; ++r) {

        unsigned spins = 0;
        while(!stop.load(std::memory_order_relaxed) &&
              phase.load(std::memory_order_acquire) < r) {
          polite_spin(spins);
        }
        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        // First predicate check: the main thread only advances phase after the
        // previous round is complete, so this should be false in normal rounds.
        if(predicate.load(std::memory_order_relaxed) >= r) {
          done.fetch_add(1, std::memory_order_release);
          continue;
        }

        arrived.fetch_add(1, std::memory_order_acq_rel);

        spins = 0;
        while(!stop.load(std::memory_order_relaxed) &&
              go.load(std::memory_order_acquire) < r) {
          polite_spin(spins);
        }
        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        // Small per-thread skew spreads the prepare_wait calls over a short
        // interval, making it more likely that notify_all lands inside at least
        // one waiter's two-phase wait window.
        burn((static_cast<unsigned>(id) * 17u + static_cast<unsigned>(r)) & 31u);

        notifier.prepare_wait(id);

        // Keep this very small: enough to provide a few distinct instruction
        // placements, not enough to intentionally wait until the predicate is
        // certainly visible.
        burn((static_cast<unsigned>(id) + static_cast<unsigned>(r)) & 7u);

        if(predicate.load(std::memory_order_relaxed) >= r) {
          notifier.cancel_wait(id);
        }
        else {
          notifier.commit_wait(id);
        }

        done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto overall_deadline =
    std::chrono::steady_clock::now() + std::chrono::seconds(22);

  for(int r = 1; r <= MAX_ROUNDS &&
                std::chrono::steady_clock::now() < overall_deadline; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    arrived.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    phase.store(r, std::memory_order_release);

    {
      const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
      unsigned spins = 0;
      while(arrived.load(std::memory_order_acquire) < W) {
        if(std::chrono::steady_clock::now() > deadline) {
          stop.store(true, std::memory_order_relaxed);
          predicate.store(MAX_ROUNDS + 1, std::memory_order_relaxed);
          phase.store(MAX_ROUNDS + 1, std::memory_order_release);
          go.store(MAX_ROUNDS + 1, std::memory_order_release);
          notifier.notify_all();
          fail("worker did not reach the round barrier");
        }
        polite_spin(spins);
      }
    }

    go.store(r, std::memory_order_release);

    // Rotate through offsets around the release point.  The shortest cases try
    // to notify before/while waiters enter pre-wait; the longer cases catch
    // waiters that have reached pre-wait or committed wait.
    const unsigned slot = static_cast<unsigned>(r) % 24u;
    if(slot < 16u) {
      burn(slot * 8u);
    }
    else if(slot < 20u) {
      burn(128u + (slot - 16u) * 128u);
    }
    else if(slot == 20u) {
      std::this_thread::yield();
    }
    else if(slot == 21u) {
      burn(1024u);
    }
    else if(slot == 22u) {
      burn(4096u);
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(1));
    }

    predicate.store(r, std::memory_order_relaxed);
    notifier.notify_all();

    {
      const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
      unsigned spins = 0;
      while(done.load(std::memory_order_acquire) < W) {
        if(std::chrono::steady_clock::now() > deadline) {
          std::fprintf(
            stderr,
            "round %d: done=%u of %zu, arrived=%u, committed_waiters=%zu\n",
            r,
            done.load(std::memory_order_relaxed),
            W,
            arrived.load(std::memory_order_relaxed),
            notifier.num_waiters()
          );
          fail("lost wakeup: waiter remained asleep after predicate was set and notify_all returned");
        }

        // Do not issue another notification here; that could mask a lost wakeup.
        polite_spin(spins);
      }
    }
  }

  stop.store(true, std::memory_order_relaxed);
  predicate.store(MAX_ROUNDS + 1, std::memory_order_relaxed);
  phase.store(MAX_ROUNDS + 1, std::memory_order_release);
  go.store(MAX_ROUNDS + 1, std::memory_order_release);
  notifier.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

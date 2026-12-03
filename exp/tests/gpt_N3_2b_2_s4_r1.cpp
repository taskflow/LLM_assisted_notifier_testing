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
  const auto start_new_round_budget = std::chrono::seconds(22);
  const auto per_round_timeout = std::chrono::seconds(2);

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> phase {-1};
  std::atomic<int> gate  {-1};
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

        // First predicate check.  The main thread does not start the notify
        // until every waiter has definitely observed this false value.
        if(predicate.load(std::memory_order_seq_cst)) {
          fail("predicate was already true before the first wait check");
        }

        ready.fetch_add(1, std::memory_order_acq_rel);

        spins = 0;
        int g;
        while((g = gate.load(std::memory_order_acquire)) < r) {
          if(phase.load(std::memory_order_acquire) != r) {
            return;
          }
          if((++spins & 0x3ffu) == 0u) {
            std::this_thread::yield();
          }
        }

        if(g != r) {
          return;
        }

        // Deliberately widen the critical interval:
        //
        //   predicate was checked and found false
        //   BUT prepare_wait has not yet published this waiter
        //
        // The main thread stores predicate=true and calls notify_all while the
        // waiters are here.  A correct event-count implementation must ensure
        // the later recheck observes the predicate, rather than letting the
        // waiter commit and sleep forever.
        std::this_thread::yield();

        unsigned delay =
          2048u +
          ((static_cast<unsigned>(r) * 1103515245u) ^
           (static_cast<unsigned>(id) * 2654435761u)) % 4096u;

        burn(delay);

        notifier.prepare_wait(id);

        // Keep the recheck close to prepare_wait.  If the notifier's
        // publication/check ordering is wrong, this is the point where a stale
        // false value can send the waiter into commit_wait after the only
        // notify_all has already returned.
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

    const auto ready_deadline = std::chrono::steady_clock::now() + per_round_timeout;

    while(ready.load(std::memory_order_acquire) < static_cast<int>(W)) {
      if(std::chrono::steady_clock::now() > ready_deadline) {
        static char msg[256];
        std::snprintf(
          msg,
          sizeof(msg),
          "round %d timed out waiting for waiters to reach the pre-prepare gap: ready=%d/%zu",
          r,
          ready.load(std::memory_order_acquire),
          W
        );
        fail(msg);
      }
      std::this_thread::yield();
    }

    // Release all waiters into the widened gap after their failed predicate
    // check but before prepare_wait.
    gate.store(r, std::memory_order_release);

    // Notify immediately.  In most iterations this happens before any waiter
    // has published itself in the notifier state.  This is the lost-wakeup
    // scenario the two-phase protocol is supposed to handle.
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
          "round %d timed out after notify_all in pre-prepare race: done=%d/%zu num_waiters=%zu",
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
  gate.store(MAX_ROUNDS, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "completed %d rounds with %zu waiters\n", completed_rounds, W);
  return 0;
}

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

struct Slot {
  tf::AtomicNotifier notifier;
  std::atomic<int> flag;
  std::atomic<int> wstage;
  std::atomic<int> nstage;

  Slot() : notifier(1), flag(0), wstage(0), nstage(0) {}
};

inline void burn(unsigned n) {
  for(volatile unsigned i = 0; i < n; ++i) {
  }
}

}  // namespace

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  // One independent waiter/notifier race per slot.  Cap the count so the test
  // remains scheduler-friendly on large machines but still creates contention.
  std::size_t pairs = hc;
  if(pairs < 4) {
    pairs = 4;
  }
  if(pairs > 32) {
    pairs = 32;
  }

  std::vector<Slot*> slots;
  slots.reserve(pairs);
  for(std::size_t i = 0; i < pairs; ++i) {
    slots.push_back(new Slot());
  }

  std::atomic<int> phase{0};
  std::atomic<int> completed{0};
  std::atomic<int> waiter_completed{0};
  std::atomic<int> notifier_completed{0};

  const int total_threads = static_cast<int>(pairs * 2);
  std::vector<std::thread> threads;
  threads.reserve(static_cast<std::size_t>(total_threads));

  auto wait_next_phase = [&](int& seen) -> int {
    unsigned spins = 0;
    for(;;) {
      int p = phase.load(std::memory_order_acquire);
      if(p < 0) {
        return -1;
      }
      if(p != seen) {
        seen = p;
        return p;
      }
      if((++spins & 0x3ffu) == 0) {
        std::this_thread::yield();
      }
    }
  };

  for(std::size_t i = 0; i < pairs; ++i) {
    threads.emplace_back([&, i] {
      int seen = 0;

      for(;;) {
        int r = wait_next_phase(seen);
        if(r < 0) {
          return;
        }

        Slot& s = *slots[i];

        s.wstage.store(1, std::memory_order_release);

        if(s.flag.load(std::memory_order_relaxed) == 0) {
          s.notifier.prepare_wait(0);
          s.wstage.store(2, std::memory_order_release);

          if(s.flag.load(std::memory_order_relaxed) != 0) {
            s.notifier.cancel_wait(0);
            s.wstage.store(4, std::memory_order_release);
          }
          else {
            // If a lost wakeup occurs, the thread will remain at this stage.
            s.wstage.store(3, std::memory_order_release);
            s.notifier.commit_wait(0);

            // The implementation shown in the prompt leaves the waiter count
            // enrolled after commit_wait returns.  A corrected implementation
            // might consume the waiter internally, so decrement only when there
            // is still a waiter to remove.
            if(s.notifier.num_waiters() != 0) {
              s.notifier.cancel_wait(0);
            }

            s.wstage.store(4, std::memory_order_release);
          }
        }
        else {
          s.wstage.store(4, std::memory_order_release);
        }

        waiter_completed.fetch_add(1, std::memory_order_acq_rel);
        completed.fetch_add(1, std::memory_order_acq_rel);
      }
    });

    threads.emplace_back([&, i] {
      int seen = 0;

      for(;;) {
        int r = wait_next_phase(seen);
        if(r < 0) {
          return;
        }

        Slot& s = *slots[i];

        // Sweep a small timing window.  Some slots notify immediately; others
        // notify after enough delay to land between the waiter's first failed
        // predicate check, prepare_wait, and second predicate check.
        unsigned delay = static_cast<unsigned>((i * 131u + static_cast<unsigned>(r) * 17u) & 2047u);
        burn(delay);

        s.flag.store(1, std::memory_order_relaxed);
        s.nstage.store(1, std::memory_order_release);
        s.notifier.notify_one();
        s.nstage.store(2, std::memory_order_release);

        notifier_completed.fetch_add(1, std::memory_order_acq_rel);
        completed.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const int max_rounds = 200000;
  const auto test_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);

  for(int round = 1; round <= max_rounds; ++round) {
    if(std::chrono::steady_clock::now() >= test_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    completed.store(0, std::memory_order_release);
    waiter_completed.store(0, std::memory_order_release);
    notifier_completed.store(0, std::memory_order_release);

    for(std::size_t i = 0; i < pairs; ++i) {
      slots[i]->flag.store(0, std::memory_order_relaxed);
      slots[i]->wstage.store(0, std::memory_order_relaxed);
      slots[i]->nstage.store(0, std::memory_order_relaxed);
    }

    const auto round_start = std::chrono::steady_clock::now();
    phase.store(round, std::memory_order_release);

    unsigned spins = 0;
    while(completed.load(std::memory_order_acquire) < total_threads) {
      const auto now = std::chrono::steady_clock::now();

      if(now - round_start > std::chrono::seconds(2) &&
         notifier_completed.load(std::memory_order_acquire) == static_cast<int>(pairs)) {

        for(std::size_t i = 0; i < pairs; ++i) {
          int ws = slots[i]->wstage.load(std::memory_order_acquire);
          int ns = slots[i]->nstage.load(std::memory_order_acquire);
          int f  = slots[i]->flag.load(std::memory_order_relaxed);

          if(f == 1 && ns == 2 && ws == 3) {
            fail("waiter remained blocked in commit_wait after predicate was set and notify_one completed");
          }
        }
      }

      if(now - round_start > std::chrono::seconds(5)) {
        fail("round did not complete within timeout");
      }

      if((++spins & 0x3ffu) == 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
      else {
        std::this_thread::yield();
      }
    }
  }

  phase.store(-1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  for(Slot* s : slots) {
    delete s;
  }

  return 0;
}

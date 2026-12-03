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

constexpr int MAX_ROUNDS = 200000;
constexpr auto MAX_RUNTIME = std::chrono::seconds(22);
constexpr auto SOFT_STUCK = std::chrono::milliseconds(3000);
constexpr auto HARD_STUCK = std::chrono::milliseconds(8000);

std::atomic<int> phase {0};

inline unsigned mix32(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

inline void burn(unsigned n) {
  for(unsigned i=0; i<n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

struct Slot {

  explicit Slot(size_t i) : notifier(1), id(i) {
  }

  tf::AtomicNotifier notifier;
  std::atomic<int> predicate {0};
  std::atomic<int> waiter_round {0};
  std::atomic<int> notifier_round {0};

  // 0 idle/reset
  // 1 waiter saw predicate false and is before prepare_wait
  // 2 waiter has returned from prepare_wait
  // 3 waiter saw predicate false after prepare_wait and is about to/in commit_wait
  // 4 waiter completed this round
  std::atomic<int> status {0};

  size_t id;
};

void wait_for_new_phase(int& local, int& r) {
  for(;;) {
    r = phase.load(std::memory_order_acquire);
    if(r != local) {
      return;
    }
    std::this_thread::yield();
  }
}

}  // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  size_t pairs = hw ? (hw / 2) : 4;
  if(pairs < 2) {
    pairs = 2;
  }
  if(pairs > 32) {
    pairs = 32;
  }

  std::fprintf(stderr, "CONFIG pairs=%zu threads=%zu max_rounds=%d\n",
               pairs, pairs * 2, MAX_ROUNDS);

  std::vector<Slot*> slots;
  slots.reserve(pairs);
  for(size_t i=0; i<pairs; ++i) {
    slots.push_back(new Slot(i));
  }

  std::vector<std::thread> threads;
  threads.reserve(pairs * 2);

  for(size_t i=0; i<pairs; ++i) {
    Slot* s = slots[i];

    threads.emplace_back([s] {
      int local = 0;

      for(;;) {
        int r = 0;
        wait_for_new_phase(local, r);
        if(r < 0) {
          return;
        }

        const unsigned h = mix32(static_cast<unsigned>(r) * 0x9e3779b9u
                               + static_cast<unsigned>(s->id) * 0x85ebca6bu);

        if(s->predicate.load(std::memory_order_relaxed) == 0) {

          s->status.store(1, std::memory_order_release);

          // Deliberately stress the dangerous window:
          //   waiter has observed predicate == false,
          //   notifier may set predicate and notify_one before prepare_wait.
          burn(h & 2047u);
          if((h & 0x40000u) == 0x40000u) {
            std::this_thread::yield();
          }

          s->notifier.prepare_wait(0);
          s->status.store(2, std::memory_order_release);

          if(s->predicate.load(std::memory_order_relaxed) != 0) {
            s->notifier.cancel_wait(0);
          }
          else {
            s->status.store(3, std::memory_order_release);
            s->notifier.commit_wait(0);
          }
        }

        s->status.store(4, std::memory_order_release);
        s->waiter_round.store(r, std::memory_order_release);
        local = r;
      }
    });

    threads.emplace_back([s] {
      int local = 0;

      for(;;) {
        int r = 0;
        wait_for_new_phase(local, r);
        if(r < 0) {
          return;
        }

        const unsigned h = mix32(static_cast<unsigned>(r) * 0x165667b1u
                               + static_cast<unsigned>(s->id) * 0xd3a2646cu);

        // Sweep relative timing between the notifier's predicate store and
        // the waiter's prepare_wait path.
        burn((h >> 5) & 2047u);
        if((h & 0x80000u) == 0x80000u) {
          std::this_thread::yield();
        }

        s->predicate.store(1, std::memory_order_relaxed);
        s->notifier.notify_one();
        s->notifier_round.store(r, std::memory_order_release);
        local = r;
      }
    });
  }

  const auto test_begin = std::chrono::steady_clock::now();

  for(int r=1; r<=MAX_ROUNDS; ++r) {

    if(std::chrono::steady_clock::now() - test_begin > MAX_RUNTIME) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    for(Slot* s : slots) {
      s->predicate.store(0, std::memory_order_relaxed);
      s->status.store(0, std::memory_order_release);
    }

    phase.store(r, std::memory_order_release);

    for(;;) {
      bool all_notifiers_done = true;
      for(Slot* s : slots) {
        if(s->notifier_round.load(std::memory_order_acquire) != r) {
          all_notifiers_done = false;
          break;
        }
      }
      if(all_notifiers_done) {
        break;
      }
      std::this_thread::yield();
    }

    const auto notifiers_done_at = std::chrono::steady_clock::now();

    for(;;) {
      bool all_waiters_done = true;
      for(Slot* s : slots) {
        if(s->waiter_round.load(std::memory_order_acquire) != r) {
          all_waiters_done = false;
          break;
        }
      }

      if(all_waiters_done) {
        break;
      }

      const auto now = std::chrono::steady_clock::now();

      if(now - notifiers_done_at > SOFT_STUCK) {
        for(Slot* s : slots) {
          if(s->waiter_round.load(std::memory_order_acquire) == r) {
            continue;
          }

          const int st = s->status.load(std::memory_order_acquire);
          const int pred = s->predicate.load(std::memory_order_relaxed);
          const size_t nw = s->notifier.num_waiters();

          if(st == 3 && pred != 0 && nw != 0) {
            std::fprintf(stderr,
              "stuck pair=%zu round=%d status=%d predicate=%d num_waiters=%zu\n",
              s->id, r, st, pred, nw);
            fail("lost wakeup: waiter stayed in commit_wait after predicate=true and notify_one completed");
          }
        }
      }

      if(now - notifiers_done_at > HARD_STUCK) {
        for(Slot* s : slots) {
          if(s->waiter_round.load(std::memory_order_acquire) != r) {
            std::fprintf(stderr,
              "hard timeout pair=%zu round=%d status=%d predicate=%d num_waiters=%zu notifier_round=%d\n",
              s->id,
              r,
              s->status.load(std::memory_order_acquire),
              s->predicate.load(std::memory_order_relaxed),
              s->notifier.num_waiters(),
              s->notifier_round.load(std::memory_order_acquire));
            break;
          }
        }
        fail("round failed to quiesce after notify_one");
      }

      std::this_thread::yield();
    }

    for(Slot* s : slots) {
      if(s->notifier.num_waiters() != 0) {
        fail("waiter count leaked after completed round");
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

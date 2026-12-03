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

#include <memory>

namespace {

constexpr int MAX_ROUNDS = 100000;
constexpr int STOP_ROUND = -1;

// Keep the overall worst case under 25 seconds: the main loop stops starting
// new rounds after about 20 seconds, and an in-progress round is allowed only
// a few more seconds before being diagnosed.
constexpr auto GLOBAL_LIMIT = std::chrono::seconds(20);
constexpr auto SUSPECT_LIMIT = std::chrono::seconds(3);
constexpr auto ROUND_LIMIT = std::chrono::seconds(4);

struct Lane {
  explicit Lane() : notifier(1) {}

  tf::AtomicNotifier notifier;
  std::atomic<int> predicate {0};

  // 0 = idle, 1 = first predicate check failed, 2 = in/about to enter
  // commit_wait, 3 = waiter finished the round.
  std::atomic<int> phase {0};

  std::atomic<int> waiter_done {0};
  std::atomic<int> notifier_done {0};
};

inline void spin_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

unsigned waiter_delay(unsigned lane, int round) {
  unsigned x = static_cast<unsigned>(round) * 1103515245u
             + lane * 2654435761u
             + 0x9e3779b9u;
  switch((x >> 28) & 7u) {
    case 0: return 0;
    case 1: return 8;
    case 2: return 32;
    case 3: return 128;
    case 4: return 512;
    case 5: return 2048;
    case 6: return 64;
    default: return 1024;
  }
}

unsigned notifier_delay(unsigned lane, int round) {
  unsigned x = static_cast<unsigned>(round) * 1664525u
             + lane * 1013904223u
             + 0x85ebca6bu;
  switch((x >> 27) & 7u) {
    case 0: return 0;
    case 1: return 0;
    case 2: return 4;
    case 3: return 16;
    case 4: return 64;
    case 5: return 256;
    case 6: return 1;
    default: return 32;
  }
}

}  // namespace

int main() {
  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) {
    hw = 4;
  }

  // One waiter and one notifier per lane.  Use at least a few lanes even on
  // small machines, but cap the count to avoid spending the whole budget on
  // scheduling overhead.
  unsigned lanes_n = hw;
  if(lanes_n < 4) {
    lanes_n = 4;
  }
  if(lanes_n > 32) {
    lanes_n = 32;
  }

  std::vector<std::unique_ptr<Lane>> lanes;
  lanes.reserve(lanes_n);
  for(unsigned i = 0; i < lanes_n; ++i) {
    lanes.emplace_back(std::make_unique<Lane>());
  }

  std::atomic<int> start_round {0};
  std::vector<std::thread> threads;
  threads.reserve(lanes_n * 2);

  for(unsigned i = 0; i < lanes_n; ++i) {
    Lane* lane = lanes[i].get();

    threads.emplace_back([lane, i, &start_round] {
      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        for(;;) {
          int s = start_round.load(std::memory_order_acquire);
          if(s == STOP_ROUND) {
            return;
          }
          if(s >= r) {
            break;
          }
          std::this_thread::yield();
        }

        // The notifier should not have set this yet; if it has, simply finish
        // the round rather than turning a control-race artifact into a failure.
        if(lane->predicate.load(std::memory_order_relaxed) != 0) {
          lane->phase.store(3, std::memory_order_relaxed);
          lane->waiter_done.store(r, std::memory_order_release);
          continue;
        }

        lane->phase.store(1, std::memory_order_relaxed);

        unsigned d = waiter_delay(i, r);
        if(((static_cast<unsigned>(r) + i) & 63u) == 0u) {
          std::this_thread::yield();
        }
        spin_delay(d);

        lane->notifier.prepare_wait(0);

        if(lane->predicate.load(std::memory_order_relaxed) != 0) {
          lane->notifier.cancel_wait(0);
          lane->phase.store(3, std::memory_order_relaxed);
          lane->waiter_done.store(r, std::memory_order_release);
          continue;
        }

        lane->phase.store(2, std::memory_order_relaxed);
        lane->notifier.commit_wait(0);

        if(lane->predicate.load(std::memory_order_relaxed) == 0) {
          fail("waiter woke while predicate was still false");
        }

        lane->phase.store(3, std::memory_order_relaxed);
        lane->waiter_done.store(r, std::memory_order_release);
      }
    });

    threads.emplace_back([lane, i, &start_round] {
      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        for(;;) {
          int s = start_round.load(std::memory_order_acquire);
          if(s == STOP_ROUND) {
            return;
          }
          if(s >= r) {
            break;
          }
          std::this_thread::yield();
        }

        unsigned spins = 0;
        while(lane->phase.load(std::memory_order_relaxed) < 1) {
          if(start_round.load(std::memory_order_relaxed) == STOP_ROUND) {
            return;
          }
          if((++spins & 1023u) == 0u) {
            std::this_thread::yield();
          }
        }

        spin_delay(notifier_delay(i, r));

        lane->predicate.store(1, std::memory_order_relaxed);
        lane->notifier.notify_one();
        lane->notifier_done.store(r, std::memory_order_release);
      }
    });
  }

  const auto global_start = std::chrono::steady_clock::now();

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(std::chrono::steady_clock::now() - global_start > GLOBAL_LIMIT) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    for(auto& p : lanes) {
      p->predicate.store(0, std::memory_order_relaxed);
      p->phase.store(0, std::memory_order_relaxed);
      p->waiter_done.store(0, std::memory_order_relaxed);
      p->notifier_done.store(0, std::memory_order_relaxed);
    }

    const auto round_start = std::chrono::steady_clock::now();
    start_round.store(r, std::memory_order_release);

    for(;;) {
      bool all_done = true;

      for(auto& p : lanes) {
        if(p->waiter_done.load(std::memory_order_acquire) != r ||
           p->notifier_done.load(std::memory_order_acquire) != r) {
          all_done = false;
          break;
        }
      }

      if(all_done) {
        break;
      }

      auto elapsed = std::chrono::steady_clock::now() - round_start;

      for(auto& p : lanes) {
        bool notifier_returned =
          p->notifier_done.load(std::memory_order_acquire) == r;
        bool waiter_not_done =
          p->waiter_done.load(std::memory_order_acquire) != r;
        bool predicate_true =
          p->predicate.load(std::memory_order_relaxed) != 0;
        bool waiter_committing =
          p->phase.load(std::memory_order_relaxed) == 2;
        bool still_registered =
          p->notifier.num_waiters() != 0;

        if(elapsed > SUSPECT_LIMIT &&
           notifier_returned &&
           waiter_not_done &&
           predicate_true &&
           waiter_committing &&
           still_registered) {
          fail("waiter remained asleep after predicate=true and notify_one returned");
        }
      }

      if(elapsed > ROUND_LIMIT) {
        fail("round timed out before all waiters completed");
      }

      std::this_thread::yield();
    }
  }

  start_round.store(STOP_ROUND, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

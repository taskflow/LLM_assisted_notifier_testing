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

struct Slot {
  tf::NonblockingNotifier notifier;

  std::atomic<int> kick;
  std::atomic<int> flag;

  // This is intentionally written after prepare_wait, unlike the weaker test
  // that announced the race before prepare_wait.  The notifier waits for this
  // marker so it is much more likely to notify during the prepare/recheck
  // interval rather than before the waiter has even entered the protocol.
  std::atomic<int> prepared;

  std::atomic<int> waiter_done;
  std::atomic<int> notifier_done;

  Slot() :
    notifier(1),
    kick(0),
    flag(0),
    prepared(0),
    waiter_done(0),
    notifier_done(0) {
  }
};

static inline void compiler_only_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

static inline void waiter_delay(unsigned x) {
  switch(x & 15u) {
    case 0:
    case 1:
    case 2:
    case 3:
      break;
    case 4:
    case 5:
      compiler_only_delay(8);
      break;
    case 6:
    case 7:
      compiler_only_delay(32);
      break;
    case 8:
      compiler_only_delay(128);
      break;
    case 9:
      std::this_thread::yield();
      break;
    case 10:
      compiler_only_delay(512);
      break;
    case 11:
      std::this_thread::yield();
      compiler_only_delay(16);
      break;
    case 12:
      compiler_only_delay(1024);
      break;
    case 13:
      std::this_thread::sleep_for(std::chrono::nanoseconds(1));
      break;
    case 14:
      compiler_only_delay(2048);
      break;
    default:
      compiler_only_delay(64);
      break;
  }
}

static inline void notifier_delay(unsigned x) {
  switch(x & 7u) {
    case 0:
    case 1:
    case 2:
    case 3:
      break;
    case 4:
      compiler_only_delay(8);
      break;
    case 5:
      compiler_only_delay(32);
      break;
    case 6:
      std::this_thread::yield();
      break;
    default:
      compiler_only_delay(128);
      break;
  }
}

static void waiter_thread(Slot* s, int index) {
  int seen = 0;

  for(;;) {
    int r = s->kick.load(std::memory_order_acquire);
    if(r == seen) {
      std::this_thread::yield();
      continue;
    }
    if(r < 0) {
      return;
    }
    seen = r;

    if(s->flag.load(std::memory_order_relaxed) == 0) {
      s->notifier.prepare_wait(0);

      // Announce only after prepare_wait has returned.  This removes the main
      // weakness in the previous test: the notifier no longer races mostly
      // against the time before prepare_wait.
      s->prepared.store(r, std::memory_order_relaxed);

      // Keep this delay short and varied.  A long delay makes the predicate
      // store too likely to become visible, causing the waiter to cancel and
      // masking the lost-wakeup race.
      waiter_delay(static_cast<unsigned>(r * 17 + index * 29));

      if(s->flag.load(std::memory_order_relaxed) == 0) {
        s->notifier.commit_wait(0);
      }
      else {
        s->notifier.cancel_wait(0);
      }
    }

    s->waiter_done.store(r, std::memory_order_release);
  }
}

static void notifier_thread(Slot* s, int index) {
  int seen = 0;

  for(;;) {
    int r = s->kick.load(std::memory_order_acquire);
    if(r == seen) {
      std::this_thread::yield();
      continue;
    }
    if(r < 0) {
      return;
    }
    seen = r;

    while(s->prepared.load(std::memory_order_relaxed) != r) {
      if(s->kick.load(std::memory_order_relaxed) < 0) {
        return;
      }
      std::this_thread::yield();
    }

    notifier_delay(static_cast<unsigned>(r * 13 + index * 7));

    s->flag.store(1, std::memory_order_relaxed);
    s->notifier.notify_one();

    s->notifier_done.store(r, std::memory_order_release);
  }
}

int main() {
  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) {
    hw = 4;
  }

  int pairs = static_cast<int>(hw * 3);
  if(pairs < 16) {
    pairs = 16;
  }
  if(pairs > 96) {
    pairs = 96;
  }

  std::vector<Slot*> slots;
  slots.reserve(static_cast<size_t>(pairs));
  for(int i = 0; i < pairs; ++i) {
    slots.push_back(new Slot());
  }

  std::vector<std::thread> waiters;
  std::vector<std::thread> notifiers;
  waiters.reserve(static_cast<size_t>(pairs));
  notifiers.reserve(static_cast<size_t>(pairs));

  for(int i = 0; i < pairs; ++i) {
    waiters.emplace_back(waiter_thread, slots[static_cast<size_t>(i)], i);
    notifiers.emplace_back(notifier_thread, slots[static_cast<size_t>(i)], i);
  }

  const auto test_start = std::chrono::steady_clock::now();
  const auto test_limit = std::chrono::seconds(23);
  const int max_rounds = 250000;

  for(int round = 1; round <= max_rounds; ++round) {
    if(std::chrono::steady_clock::now() - test_start >= test_limit) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(int i = 0; i < pairs; ++i) {
      Slot* s = slots[static_cast<size_t>(i)];
      s->flag.store(0, std::memory_order_relaxed);
      s->prepared.store(0, std::memory_order_relaxed);
    }

    for(int i = 0; i < pairs; ++i) {
      slots[static_cast<size_t>(i)]->kick.store(round, std::memory_order_release);
    }

    const auto round_start = std::chrono::steady_clock::now();

    for(;;) {
      bool all_done = true;

      for(int i = 0; i < pairs; ++i) {
        Slot* s = slots[static_cast<size_t>(i)];
        if(s->waiter_done.load(std::memory_order_acquire) != round ||
           s->notifier_done.load(std::memory_order_acquire) != round) {
          all_done = false;
          break;
        }
      }

      if(all_done) {
        break;
      }

      const auto elapsed = std::chrono::steady_clock::now() - round_start;

      if(elapsed > std::chrono::milliseconds(750)) {
        for(int i = 0; i < pairs; ++i) {
          Slot* s = slots[static_cast<size_t>(i)];

          if(s->prepared.load(std::memory_order_relaxed) == round &&
             s->notifier_done.load(std::memory_order_acquire) == round &&
             s->waiter_done.load(std::memory_order_acquire) != round &&
             s->flag.load(std::memory_order_relaxed) == 1) {
            fail("lost wakeup: waiter prepared, notifier set predicate and returned, but waiter remained asleep");
          }
        }
      }

      if(elapsed > std::chrono::seconds(6)) {
        fail("round failed to make progress within bounded timeout");
      }

      std::this_thread::yield();
    }
  }

  for(int i = 0; i < pairs; ++i) {
    slots[static_cast<size_t>(i)]->kick.store(-1, std::memory_order_release);
  }

  for(auto& t : waiters) {
    t.join();
  }
  for(auto& t : notifiers) {
    t.join();
  }

  for(Slot* s : slots) {
    delete s;
  }

  return 0;
}

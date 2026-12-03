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
  std::atomic<int> flag;
  std::atomic<int> kick;
  std::atomic<int> stage;
  std::atomic<int> waiter_done;
  std::atomic<int> notifier_done;

  Slot() :
    notifier(1),
    flag(0),
    kick(0),
    stage(0),
    waiter_done(0),
    notifier_done(0) {
  }
};

static inline void tiny_busy(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

static inline void timing_offset(unsigned x) {
  switch(x & 7u) {
    case 0:
      break;
    case 1:
      tiny_busy(16);
      break;
    case 2:
      tiny_busy(128);
      break;
    case 3:
      std::this_thread::yield();
      break;
    case 4:
      tiny_busy(1024);
      break;
    case 5:
      std::this_thread::sleep_for(std::chrono::nanoseconds(1));
      break;
    case 6:
      std::this_thread::yield();
      tiny_busy(64);
      break;
    default:
      tiny_busy(4096);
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
      // Tell the paired notifier to race with this prepare/recheck window.
      s->stage.store(r, std::memory_order_relaxed);

      s->notifier.prepare_wait(0);

      // Keep the pre-wait/recheck window open with varied short delays.
      timing_offset(static_cast<unsigned>(r * 3 + index * 11));

      if(s->flag.load(std::memory_order_relaxed) == 0) {
        s->notifier.commit_wait(0);
      }
      else {
        s->notifier.cancel_wait(0);
      }
    }
    else {
      s->stage.store(r, std::memory_order_relaxed);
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

    while(s->stage.load(std::memory_order_relaxed) != r) {
      if(s->kick.load(std::memory_order_relaxed) < 0) {
        return;
      }
      std::this_thread::yield();
    }

    // Vary the notifier's arrival point relative to prepare_wait and recheck.
    timing_offset(static_cast<unsigned>(r + index * 5));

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

  int pairs = static_cast<int>(hw * 2);
  if(pairs < 8) {
    pairs = 8;
  }
  if(pairs > 64) {
    pairs = 64;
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
  const auto test_limit = std::chrono::seconds(22);
  const int max_rounds = 20000;

  for(int round = 1; round <= max_rounds; ++round) {
    if(std::chrono::steady_clock::now() - test_start >= test_limit) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(int i = 0; i < pairs; ++i) {
      Slot* s = slots[static_cast<size_t>(i)];
      s->flag.store(0, std::memory_order_relaxed);
      s->stage.store(0, std::memory_order_relaxed);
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

      const auto now = std::chrono::steady_clock::now();
      const auto elapsed = now - round_start;

      if(elapsed > std::chrono::milliseconds(1500)) {
        for(int i = 0; i < pairs; ++i) {
          Slot* s = slots[static_cast<size_t>(i)];
          if(s->notifier_done.load(std::memory_order_acquire) == round &&
             s->waiter_done.load(std::memory_order_acquire) != round &&
             s->flag.load(std::memory_order_relaxed) == 1) {
            fail("lost wakeup: notify_one returned after setting the predicate, but the waiter did not complete");
          }
        }
      }

      if(elapsed > std::chrono::seconds(8)) {
        fail("round failed to make progress within the bounded timeout");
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

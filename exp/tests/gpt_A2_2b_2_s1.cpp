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

struct Control {
  std::atomic<int> round{0};
  std::atomic<int> notify_go{0};
  std::atomic<int> commit_go{0};
  std::atomic<bool> stop{false};
};

struct Slot {
  tf::AtomicNotifier notifier;
  std::atomic<int> prepared{0};
  std::atomic<int> notified{0};
  std::atomic<int> done{0};

  Slot() : notifier(1) {}
};

inline void spin_pause(unsigned& spins) {
  ++spins;
  std::atomic_signal_fence(std::memory_order_seq_cst);
  if((spins & 0x7ffu) == 0u) {
    std::this_thread::yield();
  }
}

inline void tiny_variable_delay(int round) {
  // Sweep a range of very small offsets between releasing notifiers and
  // releasing waiters into commit_wait.  The compiler fence keeps the loop.
  unsigned n = static_cast<unsigned>((round * 37u) & 0xffu);
  for(unsigned k = 0; k < n; ++k) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

bool all_prepared(const std::vector<Slot*>& slots, int r) {
  for(Slot* s : slots) {
    if(s->prepared.load(std::memory_order_acquire) != r) {
      return false;
    }
  }
  return true;
}

bool all_notified(const std::vector<Slot*>& slots, int r) {
  for(Slot* s : slots) {
    if(s->notified.load(std::memory_order_acquire) != r) {
      return false;
    }
  }
  return true;
}

bool all_done(const std::vector<Slot*>& slots, int r) {
  for(Slot* s : slots) {
    if(s->done.load(std::memory_order_acquire) != r) {
      return false;
    }
  }
  return true;
}

void cleanup_and_join(
  Control& ctl,
  std::vector<Slot*>& slots,
  std::vector<std::thread>& threads,
  int max_rounds
) {
  ctl.stop.store(true, std::memory_order_release);
  ctl.round.store(max_rounds + 1, std::memory_order_release);
  ctl.notify_go.store(max_rounds + 1, std::memory_order_release);
  ctl.commit_go.store(max_rounds + 1, std::memory_order_release);

  // If the main loop stopped while some waiters were committed, release them.
  for(Slot* s : slots) {
    s->notifier.notify_all();
  }

  for(std::thread& t : threads) {
    if(t.joinable()) {
      t.join();
    }
  }
}

}  // namespace

int main() {
  constexpr int MAX_ROUNDS = 10000;
  constexpr auto MAX_RUNTIME = std::chrono::seconds(22);
  constexpr auto LOST_WAKE_TIMEOUT = std::chrono::seconds(2);

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  // Parallel independent attempts per round.  Four per reported hardware
  // thread creates scheduling pressure and many race attempts, but the cap
  // avoids excessive slowdown on large machines.
  size_t pairs = static_cast<size_t>(hc) * 4u;
  if(pairs < 16u) {
    pairs = 16u;
  }
  if(pairs > 64u) {
    pairs = 64u;
  }

  std::fprintf(stderr, "PAIRS %zu\n", pairs);

  Control ctl;
  std::vector<Slot*> slots;
  slots.reserve(pairs);
  for(size_t i = 0; i < pairs; ++i) {
    slots.push_back(new Slot());
  }

  std::vector<std::thread> threads;
  threads.reserve(pairs * 2u);

  for(size_t i = 0; i < pairs; ++i) {
    Slot* s = slots[i];

    threads.emplace_back([s, &ctl]() {
      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        unsigned spins = 0;
        while(ctl.round.load(std::memory_order_acquire) < r) {
          if(ctl.stop.load(std::memory_order_acquire)) {
            return;
          }
          spin_pause(spins);
        }

        if(ctl.stop.load(std::memory_order_acquire)) {
          return;
        }

        s->notifier.prepare_wait(0);
        s->prepared.store(r, std::memory_order_release);

        spins = 0;
        while(ctl.commit_go.load(std::memory_order_acquire) < r) {
          if(ctl.stop.load(std::memory_order_acquire)) {
            s->notifier.cancel_wait(0);
            return;
          }
          spin_pause(spins);
        }

        if(ctl.stop.load(std::memory_order_acquire)) {
          s->notifier.cancel_wait(0);
          return;
        }

        s->notifier.commit_wait(0);
        s->done.store(r, std::memory_order_release);
      }
    });

    threads.emplace_back([s, &ctl]() {
      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        unsigned spins = 0;
        while(ctl.notify_go.load(std::memory_order_acquire) < r) {
          if(ctl.stop.load(std::memory_order_acquire)) {
            return;
          }
          spin_pause(spins);
        }

        if(ctl.stop.load(std::memory_order_acquire)) {
          return;
        }

        s->notifier.notify_one();
        s->notified.store(r, std::memory_order_release);
      }
    });
  }

  const auto start = std::chrono::steady_clock::now();
  bool stopped_by_time = false;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(std::chrono::steady_clock::now() - start > MAX_RUNTIME) {
      stopped_by_time = true;
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    ctl.round.store(r, std::memory_order_release);

    unsigned spins = 0;
    while(!all_prepared(slots, r)) {
      if(std::chrono::steady_clock::now() - start > MAX_RUNTIME) {
        stopped_by_time = true;
        break;
      }
      spin_pause(spins);
    }
    if(stopped_by_time) {
      break;
    }

    // Release notifiers first, then waiters shortly after.  This aims the
    // waiter at the notify-before-CAS interval in a buggy notify_one.
    ctl.notify_go.store(r, std::memory_order_release);
    tiny_variable_delay(r);
    ctl.commit_go.store(r, std::memory_order_release);

    spins = 0;
    while(!all_notified(slots, r)) {
      if(std::chrono::steady_clock::now() - start > MAX_RUNTIME) {
        stopped_by_time = true;
        break;
      }
      spin_pause(spins);
    }
    if(stopped_by_time) {
      break;
    }

    const auto deadline = std::chrono::steady_clock::now() + LOST_WAKE_TIMEOUT;
    spins = 0;
    while(!all_done(slots, r)) {
      if(std::chrono::steady_clock::now() > deadline) {
        for(size_t i = 0; i < slots.size(); ++i) {
          Slot* s = slots[i];
          if(s->done.load(std::memory_order_acquire) != r) {
            if(s->notified.load(std::memory_order_acquire) == r &&
               s->prepared.load(std::memory_order_acquire) == r &&
               s->notifier.num_waiters() != 0) {
              fail("notify_one returned, but its prepared waiter remained asleep");
            }
            fail("waiter did not complete after notify_one returned");
          }
        }
        fail("round did not complete after notify_one returned");
      }
      spin_pause(spins);
    }
  }

  cleanup_and_join(ctl, slots, threads, MAX_ROUNDS);

  for(Slot* s : slots) {
    delete s;
  }

  return 0;
}

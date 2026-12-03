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

constexpr int MAX_ROUNDS = 128;
constexpr int ATTEMPTS_PER_ROUND = 1024;

inline void spin_delay(unsigned n) {
  for(unsigned i=0; i<n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

struct Shared {
  std::atomic<int> round {0};
  std::atomic<int> finished {0};
};

struct Slot {
  tf::AtomicNotifier notifier;

  // 0: idle/reset by notifier
  // 1: notifier opened the start gate
  // 2: waiter reached the start gate; both sides may race
  std::atomic<int> state {0};

  std::atomic<bool> predicate {false};
  std::atomic<bool> waiter_done {false};
  std::atomic<bool> in_commit {false};

  Slot() : notifier(1) {}
};

void wait_for_round(Shared& shared, int r) {
  int cur = shared.round.load(std::memory_order_acquire);
  while(cur < r) {
    shared.round.wait(cur, std::memory_order_relaxed);
    cur = shared.round.load(std::memory_order_acquire);
  }
}

void mark_finished(Shared& shared) {
  int old = shared.finished.fetch_add(1, std::memory_order_acq_rel);
  shared.finished.notify_one();
  (void)old;
}

void waiter_worker(Slot& slot, Shared& shared) {
  for(int r=1; r<=MAX_ROUNDS; ++r) {
    wait_for_round(shared, r);

    for(int a=0; a<ATTEMPTS_PER_ROUND; ++a) {

      int st = slot.state.load(std::memory_order_acquire);
      while(st != 1) {
        slot.state.wait(st, std::memory_order_relaxed);
        st = slot.state.load(std::memory_order_acquire);
      }

      // Tell the notifier we are at the starting line, then immediately run
      // the normal AtomicNotifier waiting protocol.
      slot.state.store(2, std::memory_order_release);
      slot.state.notify_one();

      if(!slot.predicate.load(std::memory_order_relaxed)) {
        slot.notifier.prepare_wait(0);

        // Vary the delay after publishing the waiter count but before the
        // second predicate check.  This targets the Dekker-style race window.
        spin_delay(static_cast<unsigned>((a + 3*r) & 31));

        if(slot.predicate.load(std::memory_order_relaxed)) {
          slot.notifier.cancel_wait(0);
        }
        else {
          slot.in_commit.store(true, std::memory_order_release);
          slot.notifier.commit_wait(0);
          slot.in_commit.store(false, std::memory_order_release);
        }
      }

      slot.waiter_done.store(true, std::memory_order_release);
      slot.waiter_done.notify_one();
    }

    mark_finished(shared);
  }
}

void notifier_worker(Slot& slot, Shared& shared) {
  using clock = std::chrono::steady_clock;

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    wait_for_round(shared, r);

    for(int a=0; a<ATTEMPTS_PER_ROUND; ++a) {

      int st = slot.state.load(std::memory_order_acquire);
      while(st != 0) {
        slot.state.wait(st, std::memory_order_relaxed);
        st = slot.state.load(std::memory_order_acquire);
      }

      slot.predicate.store(false, std::memory_order_relaxed);
      slot.waiter_done.store(false, std::memory_order_release);
      slot.in_commit.store(false, std::memory_order_release);

      slot.state.store(1, std::memory_order_release);
      slot.state.notify_one();

      st = slot.state.load(std::memory_order_acquire);
      while(st != 2) {
        slot.state.wait(st, std::memory_order_relaxed);
        st = slot.state.load(std::memory_order_acquire);
      }

      // Sweep notifier timing relative to the waiter's prepare_wait and
      // second predicate check.
      spin_delay(static_cast<unsigned>((7*a + 11*r) & 63));

      slot.predicate.store(true, std::memory_order_relaxed);
      slot.notifier.notify_one();

      const auto start = clock::now();
      unsigned polls = 0;

      while(!slot.waiter_done.load(std::memory_order_acquire)) {
        ++polls;

        if((polls & 0x3ffu) == 0) {
          const auto elapsed = clock::now() - start;

          if(elapsed > std::chrono::milliseconds(200) &&
             slot.in_commit.load(std::memory_order_acquire) &&
             slot.predicate.load(std::memory_order_relaxed) &&
             slot.notifier.num_waiters() > 0) {
            fail("waiter remained asleep after predicate=true and notify_one returned");
          }

          if(elapsed > std::chrono::seconds(2)) {
            fail("waiter did not complete an attempt after notify_one");
          }

          std::this_thread::yield();
        }
        else {
          spin_delay(1);
        }
      }

      slot.state.store(0, std::memory_order_release);
      slot.state.notify_one();
    }

    mark_finished(shared);
  }
}

}  // namespace

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 2;
  }

  unsigned pairs = hc / 2;
  if(pairs < 1) {
    pairs = 1;
  }
  if(pairs > 8) {
    pairs = 8;
  }

  std::vector<Slot*> slots;
  slots.reserve(pairs);

  for(unsigned i=0; i<pairs; ++i) {
    slots.push_back(new Slot());
  }

  Shared shared;
  std::vector<std::thread> threads;
  threads.reserve(2 * pairs);

  for(unsigned i=0; i<pairs; ++i) {
    threads.emplace_back(waiter_worker, std::ref(*slots[i]), std::ref(shared));
    threads.emplace_back(notifier_worker, std::ref(*slots[i]), std::ref(shared));
  }

  const int expected_finished = static_cast<int>(2 * pairs);
  const auto hard_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(23);

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    if(std::chrono::steady_clock::now() >= hard_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    shared.finished.store(0, std::memory_order_release);
    shared.round.store(r, std::memory_order_release);
    shared.round.notify_all();

    while(shared.finished.load(std::memory_order_acquire) < expected_finished) {
      int cur = shared.finished.load(std::memory_order_acquire);
      shared.finished.wait(cur, std::memory_order_relaxed);

      if(std::chrono::steady_clock::now() >= hard_deadline) {
        break;
      }
    }

    if(shared.finished.load(std::memory_order_acquire) < expected_finished) {
      break;
    }
  }

  // Let workers that are waiting for a not-yet-issued round finish their loops.
  shared.round.store(MAX_ROUNDS, std::memory_order_release);
  shared.round.notify_all();

  for(auto& t : threads) {
    if(t.joinable()) {
      t.join();
    }
  }

  for(Slot* s : slots) {
    delete s;
  }

  return 0;
}

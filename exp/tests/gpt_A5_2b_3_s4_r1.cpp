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
  std::atomic<bool> predicate;
  std::atomic<int> waiter_done;
  std::atomic<int> notifier_done;

  Slot() :
    notifier(1),
    predicate(false),
    waiter_done(0),
    notifier_done(0) {
  }
};

inline void tiny_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

}  // namespace

int main() {
  using clock = std::chrono::steady_clock;

  // The earlier test made the notifying thread wait until the waiter had
  // definitely completed prepare_wait.  That extra synchronization largely
  // removes the interesting race: the notifier is forced to observe the
  // waiter count.  It also used notify_all, while the suspicious path is
  // notify_one.
  //
  // This test starts waiters and notifiers together and intentionally avoids
  // any handshake between prepare_wait and notify_one.  Each slot repeatedly
  // runs the normal pattern:
  //
  //   waiter:   check predicate, prepare_wait, check predicate, commit_wait
  //   notifier: store predicate, notify_one
  //
  // With a correct notifier, either the waiter observes the predicate or the
  // notifier observes the waiter and advances the epoch.  With the relaxed
  // notify_one fence bug, both sides can miss each other and the waiter can
  // sleep forever.

  unsigned hc = std::thread::hardware_concurrency();
  int slots_n = hc ? static_cast<int>(hc) * 4 : 16;
  if(slots_n < 8) {
    slots_n = 8;
  }
  if(slots_n > 128) {
    slots_n = 128;
  }

  constexpr int MAX_ROUNDS = 100000;
  constexpr auto TOTAL_BUDGET = std::chrono::seconds(23);
  constexpr auto ROUND_TIMEOUT = std::chrono::seconds(3);

  std::vector<Slot*> slots;
  slots.reserve(static_cast<size_t>(slots_n));
  for(int i = 0; i < slots_n; ++i) {
    slots.push_back(new Slot());
  }

  std::atomic<int> round{0};
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(slots_n) * 2);

  for(int i = 0; i < slots_n; ++i) {
    threads.emplace_back([&, i] {
      Slot* s = slots[static_cast<size_t>(i)];
      int seen = 0;

      for(;;) {
        int r;
        while((r = round.load(std::memory_order_acquire)) == seen) {
          std::this_thread::yield();
        }

        if(r < 0) {
          return;
        }
        seen = r;

        if(!s->predicate.load(std::memory_order_relaxed)) {
          s->notifier.prepare_wait(0);

          if(s->predicate.load(std::memory_order_relaxed)) {
            s->notifier.cancel_wait(0);
          }
          else {
            s->notifier.commit_wait(0);
          }
        }

        s->waiter_done.store(r, std::memory_order_release);
      }
    });

    threads.emplace_back([&, i] {
      Slot* s = slots[static_cast<size_t>(i)];
      int seen = 0;

      for(;;) {
        int r;
        while((r = round.load(std::memory_order_acquire)) == seen) {
          std::this_thread::yield();
        }

        if(r < 0) {
          return;
        }
        seen = r;

        // Sweep a small range of notifier skews.  Some slots notify almost
        // immediately; others notify slightly later.  This makes it much more
        // likely that at least one pair lands in the store-buffering window.
        unsigned d = static_cast<unsigned>(
          (static_cast<unsigned>(r) * 17u + static_cast<unsigned>(i) * 31u) & 127u
        );
        tiny_delay(d);

        s->predicate.store(true, std::memory_order_relaxed);
        s->notifier.notify_one();

        s->notifier_done.store(r, std::memory_order_release);
      }
    });
  }

  const auto start = clock::now();

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(clock::now() - start > TOTAL_BUDGET) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    for(Slot* s : slots) {
      s->predicate.store(false, std::memory_order_relaxed);
      s->waiter_done.store(0, std::memory_order_relaxed);
      s->notifier_done.store(0, std::memory_order_relaxed);
    }

    round.store(r, std::memory_order_release);

    const auto round_start = clock::now();

    for(;;) {
      bool all_done = true;

      for(Slot* s : slots) {
        if(s->waiter_done.load(std::memory_order_acquire) != r ||
           s->notifier_done.load(std::memory_order_acquire) != r) {
          all_done = false;
          break;
        }
      }

      if(all_done) {
        break;
      }

      if(clock::now() - round_start > ROUND_TIMEOUT) {
        fail("probable lost wakeup: notify_one raced with prepare_wait and a waiter did not finish");
      }

      std::this_thread::yield();
    }

    for(Slot* s : slots) {
      if(s->notifier.num_waiters() != 0) {
        fail("waiter count was not zero after a completed round");
      }
    }
  }

  round.store(-1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  for(Slot* s : slots) {
    delete s;
  }

  return 0;
}

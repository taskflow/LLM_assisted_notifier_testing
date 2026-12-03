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

/*
The earlier test over-serialized the interesting interleaving: it completed
notify_one() before allowing the waiter to enter commit_wait().  That verifies
only the easy "already notified while still prewaiting" path.  It does not
stress the race between commit_wait() publishing/parking the waiter and
notify_one() simultaneously consuming either the prewaiter or committed waiter.

This test puts each waiter exactly after prepare_wait() and after the required
predicate recheck, then releases the waiter and notifier together.  Across many
independent pairs and rounds, notify_one() races against commit_wait() instead
of being ordered completely before it.
*/

template <typename Pred>
static bool wait_until_deadline(Pred pred, std::chrono::steady_clock::time_point deadline) {
  int spins = 0;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return pred();
    }
    if ((++spins & 1023) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

static inline void small_pause(unsigned n) {
  for (unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
    if ((i & 63u) == 63u) {
      std::this_thread::yield();
    }
  }
}

struct Slot {
  tf::NonblockingNotifier notifier;
  std::atomic<bool> predicate;
  std::atomic<int> ready_round;
  std::atomic<int> waiter_done_round;
  std::atomic<int> notifier_done_round;

  Slot() :
    notifier(1),
    predicate(false),
    ready_round(0),
    waiter_done_round(0),
    notifier_done_round(0) {
  }
};

int main() {
  constexpr int PAIRS = 12;
  constexpr int MAX_ROUNDS = 20000;

  Slot slots[PAIRS];

  std::atomic<int> round_start{0};
  std::atomic<int> fire_round{0};
  std::atomic<int> done_count{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> threads;
  threads.reserve(PAIRS * 2);

  for (int i = 0; i < PAIRS; ++i) {
    threads.emplace_back([&, i] {
      for (int r = 1; r <= MAX_ROUNDS; ++r) {
        while (!stop.load(std::memory_order_acquire) &&
               round_start.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }
        if (stop.load(std::memory_order_acquire)) {
          return;
        }

        Slot& s = slots[i];

        if (s.predicate.load(std::memory_order_acquire)) {
          fail("predicate unexpectedly true before prepare_wait");
        }

        s.notifier.prepare_wait(0);

        if (s.predicate.load(std::memory_order_acquire)) {
          s.notifier.cancel_wait(0);
          fail("predicate unexpectedly true during pre-commit recheck");
        }

        // The waiter is now in the critical window: prepared, rechecked false,
        // and about to commit.  The notifier will be released at the same time.
        s.ready_round.store(r, std::memory_order_release);

        while (!stop.load(std::memory_order_acquire) &&
               fire_round.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }
        if (stop.load(std::memory_order_acquire)) {
          s.notifier.cancel_wait(0);
          return;
        }

        // Vary the timing so different pairs hit notify-before-CAS,
        // notify-during-CAS, and notify-after-park cases.
        unsigned delay = static_cast<unsigned>((r * 17 + i * 43) & 127);
        small_pause(delay);

        s.notifier.commit_wait(0);

        if (!s.predicate.load(std::memory_order_acquire)) {
          fail("commit_wait returned but notified predicate was not visible");
        }

        s.waiter_done_round.store(r, std::memory_order_release);
        done_count.fetch_add(1, std::memory_order_acq_rel);
      }
    });

    threads.emplace_back([&, i] {
      for (int r = 1; r <= MAX_ROUNDS; ++r) {
        while (!stop.load(std::memory_order_acquire) &&
               round_start.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }
        if (stop.load(std::memory_order_acquire)) {
          return;
        }

        while (!stop.load(std::memory_order_acquire) &&
               fire_round.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }
        if (stop.load(std::memory_order_acquire)) {
          return;
        }

        // Complementary jitter to sweep more interleavings.
        unsigned delay = static_cast<unsigned>((r * 31 + i * 71 + 19) & 127);
        small_pause(delay);

        Slot& s = slots[i];
        s.predicate.store(true, std::memory_order_release);
        s.notifier.notify_one();

        s.notifier_done_round.store(r, std::memory_order_release);
        done_count.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto test_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(23);

  int completed_rounds = 0;

  for (int round = 0; round < MAX_ROUNDS; ++round) {
    if (std::chrono::steady_clock::now() >= test_deadline) {
      break;
    }

    const int r = round + 1;
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    done_count.store(0, std::memory_order_release);

    for (int i = 0; i < PAIRS; ++i) {
      slots[i].predicate.store(false, std::memory_order_release);
      slots[i].ready_round.store(0, std::memory_order_release);
      slots[i].waiter_done_round.store(0, std::memory_order_release);
      slots[i].notifier_done_round.store(0, std::memory_order_release);
    }

    round_start.store(r, std::memory_order_release);

    if (!wait_until_deadline(
          [&] {
            for (int i = 0; i < PAIRS; ++i) {
              if (slots[i].ready_round.load(std::memory_order_acquire) != r) {
                return false;
              }
            }
            return true;
          },
          std::chrono::steady_clock::now() + std::chrono::seconds(5))) {
      fail("a waiter did not reach the prepare_wait-to-commit_wait window");
    }

    // Release commit_wait() and notify_one() together.  This is the race the
    // earlier test accidentally avoided by completing notify_one() first.
    fire_round.store(r, std::memory_order_release);

    if (!wait_until_deadline(
          [&] {
            return done_count.load(std::memory_order_acquire) == PAIRS * 2;
          },
          std::chrono::steady_clock::now() + std::chrono::seconds(5))) {

      for (int i = 0; i < PAIRS; ++i) {
        Slot& s = slots[i];

        const bool notifier_ran =
          s.notifier_done_round.load(std::memory_order_acquire) == r;
        const bool waiter_done =
          s.waiter_done_round.load(std::memory_order_acquire) == r;

        if (notifier_ran && !waiter_done) {
          const size_t parked = s.notifier.num_waiters();

          // Try to release a wrongly parked waiter before reporting.
          s.notifier.notify_all();

          if (wait_until_deadline(
                [&] {
                  return s.waiter_done_round.load(std::memory_order_acquire) == r;
                },
                std::chrono::steady_clock::now() + std::chrono::seconds(1))) {
            if (parked != 0) {
              fail("notify_one raced with commit_wait and was lost; waiter parked");
            }
            fail("notify_one raced with commit_wait and waiter completed only after rescue");
          }

          fail("waiter remained blocked after notify_one raced with commit_wait");
        }
      }

      fail("round did not complete after racing commit_wait with notify_one");
    }

    for (int i = 0; i < PAIRS; ++i) {
      if (slots[i].notifier.num_waiters() != 0) {
        fail("notifier reports a committed waiter after round completion");
      }
    }

    completed_rounds = r;
  }

  stop.store(true, std::memory_order_release);
  round_start.store(MAX_ROUNDS + 1, std::memory_order_release);
  fire_round.store(MAX_ROUNDS + 1, std::memory_order_release);

  for (int i = 0; i < PAIRS; ++i) {
    slots[i].predicate.store(true, std::memory_order_release);
    slots[i].notifier.notify_all();
  }

  for (auto& t : threads) {
    t.join();
  }

  (void)completed_rounds;
  return 0;
}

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

int main() {
  using clock = std::chrono::steady_clock;

  // The earlier test starts every round with a huge already-parked population.
  // That makes the buggy notify_one race hard to observe: after notify_one
  // advances the epoch but before it calls atomic::notify_one, a newly-entered
  // waiter can enqueue with the *new* epoch and steal the notification.  If most
  // queued waiters are old waiters, atomic::notify_one is unlikely to pick such
  // an ineligible new waiter.
  //
  // This test keeps only a small guaranteed old population, then releases a much
  // larger "stealer" population at the same time as the notify_one burst.  A
  // correct implementation must still produce one completed wait per notify_one,
  // because the old victim waiters are present before the burst begins.
  constexpr int VICTIMS  = 16;    // guaranteed waiters present before each burst
  constexpr int STEALERS = 192;   // waiters that enter concurrently with burst
  constexpr int NOTIFIERS = VICTIMS;
  constexpr int EXPECTED = NOTIFIERS;
  constexpr int N = VICTIMS + STEALERS;
  constexpr int MAX_ROUNDS = 100000;

  auto* notifier = new tf::AtomicNotifier(static_cast<size_t>(N));

  std::atomic<bool> stop{false};

  std::atomic<int> arm_phase{0};
  std::atomic<int> steal_phase{0};
  std::atomic<int> notify_phase{0};
  std::atomic<int> active_round{0};
  std::atomic<int> notifier_done{0};

  std::atomic<unsigned long long> completed{0};

  std::vector<std::atomic<unsigned char>> victim_parked(VICTIMS);
  std::vector<std::atomic<unsigned char>> stealer_parked(STEALERS);

  for(int i = 0; i < VICTIMS; ++i) {
    victim_parked[i].store(0, std::memory_order_relaxed);
  }
  for(int i = 0; i < STEALERS; ++i) {
    stealer_parked[i].store(0, std::memory_order_relaxed);
  }

  auto count_victims_parked = [&] {
    int n = 0;
    for(int i = 0; i < VICTIMS; ++i) {
      if(victim_parked[i].load(std::memory_order_acquire)) {
        ++n;
      }
    }
    return n;
  };

  auto count_stealers_parked = [&] {
    int n = 0;
    for(int i = 0; i < STEALERS; ++i) {
      if(stealer_parked[i].load(std::memory_order_acquire)) {
        ++n;
      }
    }
    return n;
  };

  std::vector<std::thread> victims;
  victims.reserve(VICTIMS);

  for(int i = 0; i < VICTIMS; ++i) {
    victims.emplace_back([&, i] {
      int seen = 0;

      for(;;) {
        int ph;
        while((ph = arm_phase.load(std::memory_order_acquire)) == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        seen = ph;

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        notifier->prepare_wait(static_cast<size_t>(i));
        victim_parked[i].store(1, std::memory_order_release);

        if(stop.load(std::memory_order_acquire)) {
          victim_parked[i].store(0, std::memory_order_release);
          notifier->cancel_wait(static_cast<size_t>(i));
          return;
        }

        notifier->commit_wait(static_cast<size_t>(i));

        victim_parked[i].store(0, std::memory_order_release);
        completed.fetch_add(1, std::memory_order_release);
      }
    });
  }

  std::vector<std::thread> stealers;
  stealers.reserve(STEALERS);

  for(int s = 0; s < STEALERS; ++s) {
    stealers.emplace_back([&, s] {
      const size_t index = static_cast<size_t>(VICTIMS + s);
      int seen = 0;

      for(;;) {
        int ph;
        while((ph = steal_phase.load(std::memory_order_acquire)) == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        seen = ph;

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        while(active_round.load(std::memory_order_acquire) == seen &&
              !stop.load(std::memory_order_acquire)) {
          notifier->prepare_wait(index);
          stealer_parked[s].store(1, std::memory_order_release);

          if(active_round.load(std::memory_order_acquire) != seen ||
             stop.load(std::memory_order_acquire)) {
            stealer_parked[s].store(0, std::memory_order_release);
            notifier->cancel_wait(index);
            break;
          }

          notifier->commit_wait(index);

          stealer_parked[s].store(0, std::memory_order_release);

          if(active_round.load(std::memory_order_acquire) == seen) {
            completed.fetch_add(1, std::memory_order_release);
          }
        }
      }
    });
  }

  std::vector<std::thread> notifiers;
  notifiers.reserve(NOTIFIERS);

  for(int p = 0; p < NOTIFIERS; ++p) {
    notifiers.emplace_back([&, p] {
      int seen = 0;

      for(;;) {
        int ph;
        while((ph = notify_phase.load(std::memory_order_acquire)) == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        seen = ph;

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // Small deterministic staggering keeps notifiers overlapping without
        // making the burst long enough for correct implementations to time out.
        for(int k = 0; k < (p & 3); ++k) {
          std::this_thread::yield();
        }

        notifier->notify_one();
        notifier_done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto global_deadline = clock::now() + std::chrono::seconds(23);

  for(int round = 1; round <= MAX_ROUNDS && clock::now() < global_deadline; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    arm_phase.store(round, std::memory_order_release);

    auto settle_deadline = clock::now() + std::chrono::milliseconds(750);
    while(count_victims_parked() < VICTIMS) {
      if(clock::now() > settle_deadline) {
        fail("victim waiters did not all enter the wait protocol");
      }
      std::this_thread::yield();
    }

    // Give the victim waiters time to reach atomic_wait.  The test remains
    // correct even if a few are still just before commit_wait, because they have
    // already prepared before the notify_one burst.
    std::this_thread::sleep_for(std::chrono::microseconds(250));

    const auto before = completed.load(std::memory_order_acquire);

    notifier_done.store(0, std::memory_order_release);
    active_round.store(round, std::memory_order_release);

    // Release notifiers first and the large stealer population immediately
    // after.  This maximizes the chance that a notifier has advanced the epoch
    // while newly-entered waiters are enqueueing with that newer epoch.
    notify_phase.store(round, std::memory_order_release);
    steal_phase.store(round, std::memory_order_release);

    auto notifier_deadline = clock::now() + std::chrono::milliseconds(250);
    while(notifier_done.load(std::memory_order_acquire) < NOTIFIERS) {
      if(clock::now() > notifier_deadline) {
        fail("notifier threads did not finish their notify_one burst");
      }
      std::this_thread::yield();
    }

    auto wake_deadline = clock::now() + std::chrono::milliseconds(250);
    while(completed.load(std::memory_order_acquire) - before <
          static_cast<unsigned long long>(EXPECTED)) {
      if(clock::now() > wake_deadline) {
        fail("notify_one lost a wakeup to a newly-entered waiter");
      }
      std::this_thread::yield();
    }

    active_round.store(0, std::memory_order_release);
    notifier->notify_all();

    auto drain_deadline = clock::now() + std::chrono::milliseconds(750);
    while(count_victims_parked() != 0 || count_stealers_parked() != 0) {
      if(clock::now() > drain_deadline) {
        fail("cleanup notify_all did not drain parked waiters");
      }
      notifier->notify_all();
      std::this_thread::yield();
    }
  }

  stop.store(true, std::memory_order_release);
  active_round.store(0, std::memory_order_release);

  arm_phase.fetch_add(1, std::memory_order_acq_rel);
  steal_phase.fetch_add(1, std::memory_order_acq_rel);
  notify_phase.fetch_add(1, std::memory_order_acq_rel);

  notifier->notify_all();

  for(auto& t : notifiers) {
    t.join();
  }
  for(auto& t : stealers) {
    t.join();
  }
  for(auto& t : victims) {
    t.join();
  }

  return 0;
}

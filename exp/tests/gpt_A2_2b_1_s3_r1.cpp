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

using clock_type = std::chrono::steady_clock;

template <typename Pred>
static bool wait_until_deadline(Pred&& pred, clock_type::time_point deadline) {
  int spins = 0;
  while(!pred()) {
    if(clock_type::now() >= deadline) {
      return false;
    }
    if(++spins < 1000) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
  return true;
}

static std::size_t clamp_size(std::size_t v, std::size_t lo, std::size_t hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

int main() {
  const auto global_start = clock_type::now();
  const auto stop_starting_rounds = global_start + std::chrono::seconds(22);
  const auto absolute_deadline = global_start + std::chrono::seconds(24);

  unsigned hc0 = std::thread::hardware_concurrency();
  std::size_t hc = hc0 ? static_cast<std::size_t>(hc0) : 8u;

  // The previous test put all waiters into a quiet, stable state and then used
  // notify_all().  That avoids the interesting race.  The bug is much more
  // likely in notify_one(), whose implementation notifies before publishing the
  // epoch change.  This test repeatedly wakes waiters with notify_one while
  // additional threads churn the waiter count to make the compare_exchange loop
  // retry and enlarge the notify-before-CAS window.
  const std::size_t num_waiters = clamp_size(hc * 2u, 8u, 32u);
  const std::size_t num_churners = clamp_size(hc * 2u, 4u, 32u);
  const std::size_t num_notifiers = clamp_size(hc, 4u, num_waiters);
  const std::size_t slots = num_waiters + num_churners;

  tf::AtomicNotifier notifier(slots);

  std::atomic<int> stop {0};

  std::atomic<int> command_round {-1};
  std::atomic<int> gate_round {-1};

  std::atomic<int> ready {0};
  std::atomic<int> entered {0};
  std::atomic<int> woke {0};

  std::atomic<int> churn_enabled {0};
  std::atomic<int> churn_ready {0};

  std::atomic<int> notify_round {-1};
  std::atomic<int> next_notify {0};
  std::atomic<int> notifier_done {0};

  std::vector<std::thread> threads;
  threads.reserve(num_waiters + num_churners + num_notifiers);

  for(std::size_t i = 0; i < num_waiters; ++i) {
    threads.emplace_back([&, i] {
      int seen = -1;

      for(;;) {
        int r = command_round.load(std::memory_order_acquire);
        while(r == seen && stop.load(std::memory_order_acquire) == 0) {
          command_round.wait(r, std::memory_order_relaxed);
          r = command_round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire) != 0) {
          break;
        }

        seen = r;

        notifier.prepare_wait(i);
        ready.fetch_add(1, std::memory_order_release);

        for(;;) {
          int g = gate_round.load(std::memory_order_acquire);
          if(g >= r) {
            break;
          }
          gate_round.wait(g, std::memory_order_relaxed);
        }

        entered.fetch_add(1, std::memory_order_release);

        notifier.commit_wait(i);

        woke.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  for(std::size_t c = 0; c < num_churners; ++c) {
    threads.emplace_back([&, c] {
      const std::size_t slot = num_waiters + c;
      churn_ready.fetch_add(1, std::memory_order_release);

      while(stop.load(std::memory_order_acquire) == 0) {
        while(churn_enabled.load(std::memory_order_acquire) == 0 &&
              stop.load(std::memory_order_acquire) == 0) {
          churn_enabled.wait(0, std::memory_order_relaxed);
        }

        if(stop.load(std::memory_order_acquire) != 0) {
          break;
        }

        while(churn_enabled.load(std::memory_order_acquire) != 0 &&
              stop.load(std::memory_order_acquire) == 0) {
          notifier.prepare_wait(slot);

          // Hold the transient waiter count briefly.  This makes notify_one's
          // CAS more likely to fail after it has already performed notify_one().
          for(int k = 0; k < 128; ++k) {
            std::atomic_signal_fence(std::memory_order_seq_cst);
          }

          notifier.cancel_wait(slot);
        }
      }
    });
  }

  for(std::size_t p = 0; p < num_notifiers; ++p) {
    threads.emplace_back([&] {
      int seen = -1;

      for(;;) {
        int r = notify_round.load(std::memory_order_acquire);
        while(r == seen && stop.load(std::memory_order_acquire) == 0) {
          notify_round.wait(r, std::memory_order_relaxed);
          r = notify_round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire) != 0) {
          break;
        }

        seen = r;

        for(;;) {
          int k = next_notify.fetch_add(1, std::memory_order_acq_rel);
          if(k >= static_cast<int>(num_waiters)) {
            break;
          }
          notifier.notify_one();
        }

        notifier_done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  if(!wait_until_deadline([&] {
       return churn_ready.load(std::memory_order_acquire) == static_cast<int>(num_churners);
     }, global_start + std::chrono::seconds(2))) {
    fail("churner threads did not start");
  }

  int round = 0;

  while(clock_type::now() < stop_starting_rounds) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    auto round_deadline = clock_type::now() + std::chrono::seconds(1);
    if(round_deadline > absolute_deadline) {
      round_deadline = absolute_deadline;
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier has leftover waiters at start of round");
    }

    ready.store(0, std::memory_order_release);
    entered.store(0, std::memory_order_release);
    woke.store(0, std::memory_order_release);

    command_round.store(round, std::memory_order_release);
    command_round.notify_all();

    if(!wait_until_deadline([&] {
         return ready.load(std::memory_order_acquire) == static_cast<int>(num_waiters) &&
                notifier.num_waiters() >= num_waiters;
       }, round_deadline)) {
      fail("not all waiters reached prepared state");
    }

    churn_enabled.store(1, std::memory_order_release);
    churn_enabled.notify_all();

    gate_round.store(round, std::memory_order_release);
    gate_round.notify_all();

    if(!wait_until_deadline([&] {
         return entered.load(std::memory_order_acquire) == static_cast<int>(num_waiters);
       }, round_deadline)) {
      fail("not all waiters entered commit_wait");
    }

    // Give the waiters a chance to actually block in atomic::wait.  A correct
    // notifier is still allowed to notify before this point, but this delay
    // makes the buggy notify-before-CAS order much easier to observe.
    std::this_thread::sleep_for(std::chrono::microseconds(50));

    next_notify.store(0, std::memory_order_release);
    notifier_done.store(0, std::memory_order_release);

    notify_round.store(round, std::memory_order_release);
    notify_round.notify_all();

    // Keep churn active briefly while notify_one calls are in progress.  If the
    // notifier workers do not finish quickly, stop the churn so a correct
    // implementation cannot be penalized for excessive CAS interference.
    const auto churn_until = clock_type::now() + std::chrono::microseconds(800);
    wait_until_deadline([&] {
      return notifier_done.load(std::memory_order_acquire) == static_cast<int>(num_notifiers);
    }, churn_until);

    churn_enabled.store(0, std::memory_order_release);

    if(!wait_until_deadline([&] {
         return notifier_done.load(std::memory_order_acquire) == static_cast<int>(num_notifiers);
       }, round_deadline)) {
      fail("notify_one workers did not finish");
    }

    if(!wait_until_deadline([&] {
         int n = woke.load(std::memory_order_acquire);
         if(n > static_cast<int>(num_waiters)) {
           fail("too many waiters woke");
         }
         return n == static_cast<int>(num_waiters);
       }, round_deadline)) {
      fail("timeout waiting for waiters after notify_one calls");
    }

    if(!wait_until_deadline([&] {
         return notifier.num_waiters() == 0;
       }, round_deadline)) {
      fail("notifier still reports waiters after successful wakeup");
    }

    ++round;
  }

  stop.store(1, std::memory_order_release);

  command_round.fetch_add(1, std::memory_order_acq_rel);
  command_round.notify_all();

  gate_round.fetch_add(1, std::memory_order_acq_rel);
  gate_round.notify_all();

  notify_round.fetch_add(1, std::memory_order_acq_rel);
  notify_round.notify_all();

  churn_enabled.store(1, std::memory_order_release);
  churn_enabled.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still reports waiters at shutdown");
  }

  return 0;
}

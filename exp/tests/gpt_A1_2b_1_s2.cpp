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

using SteadyClock = std::chrono::steady_clock;

static constexpr int WAITERS = 16;
static constexpr int NOTIFIER_SLOTS = WAITERS + 1;
static constexpr int MAX_ROUNDS = 5000;

template <typename Pred>
void wait_until_or_fail(Pred&& pred, SteadyClock::time_point deadline, const char* why) {
  while(!pred()) {
    if(SteadyClock::now() >= deadline) {
      fail(why);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

int main() {
  tf::AtomicNotifier notifier(NOTIFIER_SLOTS);

  std::atomic<int> round {0};
  std::atomic<int> commit_gate {0};
  std::atomic<bool> stop {false};

  std::atomic<int> prepared {0};
  std::atomic<int> committing {0};
  std::atomic<int> woken {0};

  std::vector<std::thread> threads;
  threads.reserve(WAITERS);

  for(int i=0; i<WAITERS; ++i) {
    threads.emplace_back([&, i] {
      for(int r=1; r<=MAX_ROUNDS; ++r) {
        int cur = round.load(std::memory_order_acquire);
        while(cur < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          round.wait(cur, std::memory_order_relaxed);
          cur = round.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire) || cur != r) {
          return;
        }

        notifier.prepare_wait(static_cast<size_t>(i));
        prepared.fetch_add(1, std::memory_order_release);

        cur = commit_gate.load(std::memory_order_acquire);
        while(cur < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          commit_gate.wait(cur, std::memory_order_relaxed);
          cur = commit_gate.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire) || cur != r) {
          return;
        }

        // This is the last instruction in the test thread before entering
        // AtomicNotifier::commit_wait.  The main thread waits for every waiter
        // to reach this point, then lets them settle in commit_wait before
        // notifying.
        committing.fetch_add(1, std::memory_order_release);

        notifier.commit_wait(static_cast<size_t>(i));

        int n = woken.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(n > WAITERS) {
          fail("more threads woke than expected");
        }
      }
    });
  }

  const auto hard_deadline = SteadyClock::now() + std::chrono::seconds(24);

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    if(SteadyClock::now() + std::chrono::seconds(3) >= hard_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_relaxed);
    committing.store(0, std::memory_order_relaxed);
    woken.store(0, std::memory_order_relaxed);

    round.store(r, std::memory_order_release);
    round.notify_all();

    wait_until_or_fail([&] {
      return prepared.load(std::memory_order_acquire) == WAITERS;
    }, SteadyClock::now() + std::chrono::seconds(2),
       "timeout preparing all waiters");

    wait_until_or_fail([&] {
      return notifier.num_waiters() == static_cast<size_t>(WAITERS);
    }, SteadyClock::now() + std::chrono::seconds(2),
       "notifier did not record all prepared waiters");

    commit_gate.store(r, std::memory_order_release);
    commit_gate.notify_all();

    wait_until_or_fail([&] {
      return committing.load(std::memory_order_acquire) == WAITERS;
    }, SteadyClock::now() + std::chrono::seconds(2),
       "timeout forcing all waiters to commit_wait");

    // Give every thread that has reached the last pre-commit marker time to
    // enter the atomic wait.  If any waiter returns before notification, the
    // notifier is broken.
    const auto settle_until = SteadyClock::now() + std::chrono::milliseconds(1);
    while(SteadyClock::now() < settle_until) {
      if(woken.load(std::memory_order_acquire) != 0) {
        fail("waiter woke before notification");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    if(woken.load(std::memory_order_acquire) != 0) {
      fail("waiter woke before notification");
    }

    if(notifier.num_waiters() != static_cast<size_t>(WAITERS)) {
      fail("waiter count changed before notification");
    }

    // Alternate between notify_all and notify_n(WAITERS).  Because the notifier
    // has WAITERS+1 slots, notify_n(WAITERS) exercises the notify_one loop
    // rather than degenerating into notify_all.
    if((r & 1) == 0) {
      notifier.notify_all();
    }
    else {
      notifier.notify_n(static_cast<size_t>(WAITERS));
    }

    wait_until_or_fail([&] {
      int n = woken.load(std::memory_order_acquire);
      if(n > WAITERS) {
        fail("more threads woke than expected");
      }
      return n == WAITERS;
    }, SteadyClock::now() + std::chrono::seconds(2),
       "lost wakeup: notified committed waiters did not all wake");

    if(woken.load(std::memory_order_acquire) != WAITERS) {
      fail("wrong number of threads woke");
    }

    wait_until_or_fail([&] {
      return notifier.num_waiters() == 0;
    }, SteadyClock::now() + std::chrono::seconds(2),
       "woken waiters did not deregister");
  }

  stop.store(true, std::memory_order_release);
  round.store(MAX_ROUNDS + 1, std::memory_order_release);
  commit_gate.store(MAX_ROUNDS + 1, std::memory_order_release);
  round.notify_all();
  commit_gate.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("test ended with registered waiters");
  }

  return 0;
}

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

constexpr int NUM_WAITERS = 64;
constexpr int MAX_ROUNDS  = 100000;

template <typename Pred>
bool wait_until(Pred&& pred, std::chrono::steady_clock::time_point deadline) {
  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

bool wait_for_atomic_at_least(
  const std::atomic<int>& a,
  int value,
  std::chrono::steady_clock::time_point deadline
) {
  int seen = a.load(std::memory_order_acquire);
  while(seen < value) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    a.wait(seen, std::memory_order_relaxed);
    seen = a.load(std::memory_order_acquire);
  }
  return true;
}

}  // namespace

int main() {
  using clock = std::chrono::steady_clock;

  tf::AtomicNotifier notifier(NUM_WAITERS);

  std::atomic<int> round{0};
  std::atomic<int> commit_round{0};
  std::atomic<int> notify_round{0};
  std::atomic<bool> stopping{false};

  std::atomic<int> prepared{0};
  std::atomic<int> entered_commit{0};
  std::atomic<int> woke{0};
  std::atomic<int> done{0};
  std::atomic<int> notifications_done{0};

  std::vector<std::thread> waiters;
  std::vector<std::thread> notifiers;
  waiters.reserve(NUM_WAITERS);
  notifiers.reserve(NUM_WAITERS);

  for(int id = 0; id < NUM_WAITERS; ++id) {
    waiters.emplace_back([&, id] {
      for(int r = 1; ; ++r) {
        if(!wait_for_atomic_at_least(round, r, clock::now() + std::chrono::hours(24))) {
          return;
        }

        if(stopping.load(std::memory_order_acquire)) {
          return;
        }

        notifier.prepare_wait(static_cast<size_t>(id));
        prepared.fetch_add(1, std::memory_order_acq_rel);

        int cseen = commit_round.load(std::memory_order_acquire);
        while(cseen < r) {
          if(stopping.load(std::memory_order_acquire)) {
            notifier.cancel_wait(static_cast<size_t>(id));
            return;
          }
          commit_round.wait(cseen, std::memory_order_relaxed);
          cseen = commit_round.load(std::memory_order_acquire);
        }

        if(stopping.load(std::memory_order_acquire)) {
          notifier.cancel_wait(static_cast<size_t>(id));
          return;
        }

        entered_commit.fetch_add(1, std::memory_order_acq_rel);

        notifier.commit_wait(static_cast<size_t>(id));

        const int n = woke.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(n > NUM_WAITERS) {
          fail("more waiters woke than were created");
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  for(int id = 0; id < NUM_WAITERS; ++id) {
    notifiers.emplace_back([&] {
      for(int r = 1; ; ++r) {
        if(!wait_for_atomic_at_least(notify_round, r, clock::now() + std::chrono::hours(24))) {
          return;
        }

        if(stopping.load(std::memory_order_acquire)) {
          return;
        }

        // The previous test only exercised notify_all after the waiters were
        // safely blocked.  The race is in notify_one: it performs the atomic
        // notify before advancing the epoch.  A waiter can consume that notify,
        // observe the old epoch, go back to sleep, and then miss the later epoch
        // update.  Starting many notify_one calls simultaneously greatly widens
        // the chance that at least one waiter runs in that vulnerable window.
        notifier.notify_one();

        notifications_done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto stop_time = clock::now() + std::chrono::seconds(22);
  int completed_rounds = 0;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(clock::now() >= stop_time) {
      break;
    }

    completed_rounds = r;

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_release);
    entered_commit.store(0, std::memory_order_release);
    woke.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);
    notifications_done.store(0, std::memory_order_release);

    round.store(r, std::memory_order_release);
    round.notify_all();

    auto deadline = clock::now() + std::chrono::seconds(4);

    if(!wait_until([&] {
      return prepared.load(std::memory_order_acquire) == NUM_WAITERS &&
             notifier.num_waiters() == static_cast<size_t>(NUM_WAITERS);
    }, deadline)) {
      fail("not all waiters reached the prepared state");
    }

    commit_round.store(r, std::memory_order_release);
    commit_round.notify_all();

    deadline = clock::now() + std::chrono::seconds(4);

    if(!wait_until([&] {
      return entered_commit.load(std::memory_order_acquire) == NUM_WAITERS;
    }, deadline)) {
      fail("not all waiters entered commit_wait");
    }

    const auto settle_until = clock::now() + std::chrono::milliseconds(2);
    while(clock::now() < settle_until) {
      std::this_thread::yield();
    }

    if(woke.load(std::memory_order_acquire) != 0) {
      fail("a waiter returned before any notify_one call");
    }

    notify_round.store(r, std::memory_order_release);
    notify_round.notify_all();

    deadline = clock::now() + std::chrono::seconds(4);

    if(!wait_until([&] {
      return notifications_done.load(std::memory_order_acquire) == NUM_WAITERS;
    }, deadline)) {
      fail("not all notifier threads completed notify_one");
    }

    if(!wait_until([&] {
      return woke.load(std::memory_order_acquire) == NUM_WAITERS;
    }, deadline)) {
      fail("lost wakeup or deadlock after notify_one storm");
    }

    if(woke.load(std::memory_order_acquire) != NUM_WAITERS) {
      fail("wrong number of waiters woke");
    }

    if(!wait_until([&] {
      return done.load(std::memory_order_acquire) == NUM_WAITERS;
    }, deadline)) {
      fail("woken waiters did not all finish the round");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter count did not return to zero");
    }
  }

  stopping.store(true, std::memory_order_release);

  round.store(completed_rounds + 1, std::memory_order_release);
  commit_round.store(completed_rounds + 1, std::memory_order_release);
  notify_round.store(completed_rounds + 1, std::memory_order_release);

  round.notify_all();
  commit_round.notify_all();
  notify_round.notify_all();

  // Harmless on a correct run, but ensures shutdown cannot leave a waiter
  // blocked if the loop exits exactly as a round boundary is crossed.
  notifier.notify_all();

  for(auto& t : notifiers) {
    t.join();
  }

  for(auto& t : waiters) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("waiters remain after shutdown");
  }

  return 0;
}

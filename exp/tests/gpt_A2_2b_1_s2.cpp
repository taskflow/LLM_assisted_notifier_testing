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

constexpr int NUM_WAITERS = 32;
constexpr int MAX_ROUNDS  = 2000;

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

}  // namespace

int main() {
  using clock = std::chrono::steady_clock;

  tf::AtomicNotifier notifier(NUM_WAITERS);

  std::atomic<int> round{0};
  std::atomic<int> commit_round{0};
  std::atomic<bool> stopping{false};

  std::atomic<int> prepared{0};
  std::atomic<int> entered_commit{0};
  std::atomic<int> woke{0};
  std::atomic<int> done{0};

  std::vector<std::thread> threads;
  threads.reserve(NUM_WAITERS);

  for(int id = 0; id < NUM_WAITERS; ++id) {
    threads.emplace_back([&, id] {
      for(int r = 1; ; ++r) {
        int seen = round.load(std::memory_order_acquire);
        while(seen < r) {
          if(stopping.load(std::memory_order_acquire)) {
            return;
          }
          round.wait(seen, std::memory_order_relaxed);
          seen = round.load(std::memory_order_acquire);
        }

        if(stopping.load(std::memory_order_acquire)) {
          return;
        }

        notifier.prepare_wait(static_cast<size_t>(id));
        prepared.fetch_add(1, std::memory_order_acq_rel);

        int cseen = commit_round.load(std::memory_order_acquire);
        while(cseen < r) {
          if(stopping.load(std::memory_order_acquire)) {
            return;
          }
          commit_round.wait(cseen, std::memory_order_relaxed);
          cseen = commit_round.load(std::memory_order_acquire);
        }

        if(stopping.load(std::memory_order_acquire)) {
          return;
        }

        entered_commit.fetch_add(1, std::memory_order_acq_rel);

        notifier.commit_wait(static_cast<size_t>(id));

        const int n = woke.fetch_add(1, std::memory_order_acq_rel) + 1;
        if(n > NUM_WAITERS) {
          fail("more threads woke than were created");
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto latest_start = clock::now() + std::chrono::seconds(20);

  int completed_rounds = 0;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(clock::now() >= latest_start) {
      break;
    }

    completed_rounds = r;

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_release);
    entered_commit.store(0, std::memory_order_release);
    woke.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    round.store(r, std::memory_order_release);
    round.notify_all();

    auto deadline = clock::now() + std::chrono::seconds(4);

    if(!wait_until([&] {
      return prepared.load(std::memory_order_acquire) == NUM_WAITERS &&
             notifier.num_waiters() == static_cast<size_t>(NUM_WAITERS);
    }, deadline)) {
      fail("not all threads reached the prepared waiter state");
    }

    commit_round.store(r, std::memory_order_release);
    commit_round.notify_all();

    deadline = clock::now() + std::chrono::seconds(4);

    if(!wait_until([&] {
      return entered_commit.load(std::memory_order_acquire) == NUM_WAITERS;
    }, deadline)) {
      fail("not all threads entered the committed waiter state");
    }

    // Give every waiter a scheduling window to execute the blocking part of
    // commit_wait before the notification is issued.  With no notification yet,
    // a correct notifier must not let any waiter return.
    const auto settle_until = clock::now() + std::chrono::milliseconds(2);
    while(clock::now() < settle_until) {
      std::this_thread::yield();
    }

    if(woke.load(std::memory_order_acquire) != 0) {
      fail("a waiter returned before notify_all");
    }

    notifier.notify_all();

    deadline = clock::now() + std::chrono::seconds(4);

    if(!wait_until([&] {
      return woke.load(std::memory_order_acquire) == NUM_WAITERS;
    }, deadline)) {
      fail("lost wakeup or deadlock after notify_all");
    }

    if(woke.load(std::memory_order_acquire) != NUM_WAITERS) {
      fail("wrong number of threads woke");
    }

    if(!wait_until([&] {
      return done.load(std::memory_order_acquire) == NUM_WAITERS;
    }, deadline)) {
      fail("woken threads did not all finish the round");
    }

    if(notifier.num_waiters() != 0) {
      fail("waiter count did not return to zero");
    }
  }

  stopping.store(true, std::memory_order_release);
  round.store(completed_rounds + 1, std::memory_order_release);
  commit_round.store(completed_rounds + 1, std::memory_order_release);
  round.notify_all();
  commit_round.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("waiters remain after shutdown");
  }

  return 0;
}

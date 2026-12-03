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

using namespace std::chrono_literals;

template <typename P>
bool wait_until_pred(P&& pred, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  unsigned spins = 0;

  while(!pred()) {
    if(std::chrono::steady_clock::now() >= deadline) {
      return false;
    }

    if(spins++ < 1000) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(100us);
    }
  }

  return true;
}

int main() {
  constexpr int NUM_WAITERS = 32;

  // Make the notifier one slot larger so notify_n(NUM_WAITERS) exercises the
  // notify_one loop rather than taking AtomicNotifier::notify_all.
  constexpr int NOTIFIER_SLOTS = NUM_WAITERS + 1;

  constexpr int MAX_ROUNDS = 2000;
  constexpr auto ROUND_TIMEOUT = 3000ms;
  constexpr auto COMMIT_SETTLE_TIME = 2ms;
  constexpr auto GLOBAL_TIME_LIMIT = 21s;

  tf::AtomicNotifier notifier(NOTIFIER_SLOTS);

  std::atomic<int> current_round {0};
  std::atomic<int> commit_round  {0};

  std::atomic<int> ready      {0};
  std::atomic<int> committing {0};
  std::atomic<int> woke       {0};
  std::atomic<int> done       {0};

  std::vector<std::thread> threads;
  threads.reserve(NUM_WAITERS);

  for(int i=0; i<NUM_WAITERS; ++i) {
    threads.emplace_back([&, i] {
      int seen_round = 0;

      for(;;) {
        int r = current_round.load();

        while(r == seen_round) {
          current_round.wait(r);
          r = current_round.load();
        }

        if(r < 0) {
          return;
        }

        seen_round = r;

        notifier.prepare_wait(static_cast<size_t>(i));

        if(ready.fetch_add(1) + 1 > NUM_WAITERS) {
          fail("too many threads entered prepared waiter state");
        }

        int cr = commit_round.load();
        while(cr < seen_round) {
          commit_round.wait(cr);
          cr = commit_round.load();
        }

        if(cr != seen_round) {
          fail("commit round skipped");
        }

        // This is immediately before commit_wait.  The main thread waits until
        // every waiter has reached this point, then gives them a quiet period to
        // enter the atomic wait before notifying.
        if(committing.fetch_add(1) + 1 > NUM_WAITERS) {
          fail("too many threads entered committed waiter state");
        }

        notifier.commit_wait(static_cast<size_t>(i));

        if(woke.fetch_add(1) + 1 > NUM_WAITERS) {
          fail("too many threads woke");
        }

        if(done.fetch_add(1) + 1 > NUM_WAITERS) {
          fail("too many threads completed a round");
        }
      }
    });
  }

  const auto start = std::chrono::steady_clock::now();
  int completed_rounds = 0;

  for(int round=1; round<=MAX_ROUNDS; ++round) {
    if(std::chrono::steady_clock::now() - start >= GLOBAL_TIME_LIMIT) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    ready.store(0);
    committing.store(0);
    woke.store(0);
    done.store(0);

    if(notifier.num_waiters() != 0) {
      fail("waiter count was nonzero at start of round");
    }

    current_round.store(round);
    current_round.notify_all();

    if(!wait_until_pred([&] {
      return ready.load() == NUM_WAITERS &&
             notifier.num_waiters() == static_cast<size_t>(NUM_WAITERS);
    }, ROUND_TIMEOUT)) {
      std::fprintf(
        stderr,
        "ready=%d waiters=%zu expected=%d\n",
        ready.load(),
        notifier.num_waiters(),
        NUM_WAITERS
      );
      fail("not all threads reached prepared waiter state");
    }

    if(woke.load() != 0 || done.load() != 0) {
      fail("a thread woke before commit was released");
    }

    commit_round.store(round);
    commit_round.notify_all();

    if(!wait_until_pred([&] {
      return committing.load() == NUM_WAITERS &&
             notifier.num_waiters() == static_cast<size_t>(NUM_WAITERS);
    }, ROUND_TIMEOUT)) {
      std::fprintf(
        stderr,
        "committing=%d waiters=%zu expected=%d\n",
        committing.load(),
        notifier.num_waiters(),
        NUM_WAITERS
      );
      fail("not all threads reached committed waiter state");
    }

    std::this_thread::sleep_for(COMMIT_SETTLE_TIME);

    if(woke.load() != 0 || done.load() != 0) {
      fail("a thread woke before notification");
    }

    if(notifier.num_waiters() != static_cast<size_t>(NUM_WAITERS)) {
      fail("waiter count changed before notification");
    }

    notifier.notify_n(static_cast<size_t>(NUM_WAITERS));

    if(!wait_until_pred([&] {
      if(woke.load() > NUM_WAITERS) {
        fail("more threads woke than expected");
      }
      return done.load() == NUM_WAITERS;
    }, ROUND_TIMEOUT)) {
      std::fprintf(
        stderr,
        "woke=%d done=%d waiters=%zu expected=%d\n",
        woke.load(),
        done.load(),
        notifier.num_waiters(),
        NUM_WAITERS
      );
      fail("lost wakeup or deadlock after notification");
    }

    if(woke.load() != NUM_WAITERS) {
      std::fprintf(stderr, "woke=%d expected=%d\n", woke.load(), NUM_WAITERS);
      fail("wrong number of threads woke");
    }

    if(done.load() != NUM_WAITERS) {
      std::fprintf(stderr, "done=%d expected=%d\n", done.load(), NUM_WAITERS);
      fail("wrong number of threads completed");
    }

    if(notifier.num_waiters() != 0) {
      std::fprintf(stderr, "waiters=%zu expected=0\n", notifier.num_waiters());
      fail("waiter count was nonzero after round");
    }

    completed_rounds = round;
  }

  if(completed_rounds == 0) {
    fail("no rounds executed");
  }

  current_round.store(-1);
  current_round.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

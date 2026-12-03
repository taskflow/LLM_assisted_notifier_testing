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

constexpr int MAX_ROUNDS = 10000;

void wait_until_at_least(std::atomic<int>& a, int v) {
  while(true) {
    int cur = a.load(std::memory_order_acquire);
    if(cur >= v) {
      return;
    }
    a.wait(cur, std::memory_order_relaxed);
  }
}

}  // namespace

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  int pairs = hc ? static_cast<int>(hc / 2) : 4;
  if(pairs < 2) {
    pairs = 2;
  }
  if(pairs > 8) {
    pairs = 8;
  }

  std::vector<tf::AtomicNotifier*> notifiers;
  notifiers.reserve(static_cast<size_t>(pairs));
  for(int i=0; i<pairs; ++i) {
    notifiers.push_back(new tf::AtomicNotifier(1));
  }

  // One independent predicate per waiter/notifier pair.
  //
  // The predicate is intentionally accessed with relaxed atomics.  The notifier
  // protocol is supposed to supply the necessary Dekker-style ordering via the
  // fences in prepare_wait and notify_one.  If notify_one lacks the required
  // fence, both sides can miss each other:
  //
  //   waiter:   prepare_wait(); load predicate == false; commit_wait();
  //   notifier: store predicate = true; notify_one(); sees no waiter
  //
  // and the waiter can sleep forever.
  std::vector<std::atomic<int>> predicate(static_cast<size_t>(pairs));
  std::vector<std::atomic<int>> about_to_prepare(static_cast<size_t>(pairs));

  for(int i=0; i<pairs; ++i) {
    predicate[i].store(0, std::memory_order_relaxed);
    about_to_prepare[i].store(0, std::memory_order_relaxed);
  }

  std::atomic<int> start_round {0};
  std::atomic<int> done_count {0};
  std::atomic<int> notified_count {0};

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(2 * pairs));

  for(int i=0; i<pairs; ++i) {
    threads.emplace_back([&, i] {
      tf::AtomicNotifier& notifier = *notifiers[static_cast<size_t>(i)];

      for(int r=1; r<=MAX_ROUNDS; ++r) {
        wait_until_at_least(start_round, r);

        if(predicate[static_cast<size_t>(i)].load(std::memory_order_relaxed) == r) {
          fail("predicate became true before waiter announced the race point");
        }

        // Tell the paired notifier to store the predicate and call notify_one.
        // This signal is deliberately before prepare_wait so the notification
        // races with the waiter registration and predicate recheck.
        about_to_prepare[static_cast<size_t>(i)].store(r, std::memory_order_release);
        about_to_prepare[static_cast<size_t>(i)].notify_one();

        // Vary the interleaving.  Some rounds let the notifier run first; other
        // rounds keep the operations very close together.
        if(((r + i) & 7) == 0) {
          std::this_thread::yield();
        }

        notifier.prepare_wait(0);

        if(predicate[static_cast<size_t>(i)].load(std::memory_order_relaxed) == r) {
          notifier.cancel_wait(0);
        }
        else {
          notifier.commit_wait(0);
        }

        done_count.fetch_add(1, std::memory_order_release);
        done_count.notify_all();
      }
    });

    threads.emplace_back([&, i] {
      tf::AtomicNotifier& notifier = *notifiers[static_cast<size_t>(i)];

      for(int r=1; r<=MAX_ROUNDS; ++r) {
        wait_until_at_least(about_to_prepare[static_cast<size_t>(i)], r);

        predicate[static_cast<size_t>(i)].store(r, std::memory_order_relaxed);
        notifier.notify_one();

        notified_count.fetch_add(1, std::memory_order_release);
        notified_count.notify_all();
      }
    });
  }

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    done_count.store(0, std::memory_order_relaxed);
    notified_count.store(0, std::memory_order_relaxed);

    for(int i=0; i<pairs; ++i) {
      if(notifiers[static_cast<size_t>(i)]->num_waiters() != 0) {
        fail("notifier has a leftover waiter at start of round");
      }
      predicate[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
    }

    start_round.store(r, std::memory_order_release);
    start_round.notify_all();

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);

    while(std::chrono::steady_clock::now() < deadline) {
      int d = done_count.load(std::memory_order_acquire);
      int n = notified_count.load(std::memory_order_acquire);

      if(d == pairs && n == pairs) {
        break;
      }

      if(d > pairs) {
        fail("too many waiters completed the round");
      }

      if(n > pairs) {
        fail("too many notifiers completed the round");
      }

      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    int d = done_count.load(std::memory_order_acquire);
    int n = notified_count.load(std::memory_order_acquire);

    if(d != pairs || n != pairs) {
      bool stuck_waiter = false;

      for(int i=0; i<pairs; ++i) {
        if(notifiers[static_cast<size_t>(i)]->num_waiters() != 0) {
          stuck_waiter = true;
        }
      }

      if(n == pairs && stuck_waiter) {
        fail("lost wakeup: waiter remained registered after notify_one returned");
      }

      fail("timeout waiting for racing notify_one/commit_wait round to finish");
    }

    for(int i=0; i<pairs; ++i) {
      if(notifiers[static_cast<size_t>(i)]->num_waiters() != 0) {
        fail("waiter was not deregistered after round completed");
      }
    }
  }

  for(auto& t : threads) {
    t.join();
  }

  for(auto* n : notifiers) {
    if(n->num_waiters() != 0) {
      fail("notifier still has waiters at test end");
    }
    delete n;
  }

  return 0;
}

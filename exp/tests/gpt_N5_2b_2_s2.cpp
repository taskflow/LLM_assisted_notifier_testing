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

bool try_take(std::atomic<int>& tokens) {
  int t = tokens.load(std::memory_order_acquire);
  while(t > 0) {
    if(tokens.compare_exchange_weak(
         t, t - 1,
         std::memory_order_acq_rel,
         std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

void tiny_pause(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

}  // namespace

int main() {
  using clock = std::chrono::steady_clock;

  const unsigned hc0 = std::thread::hardware_concurrency();
  const unsigned hc = hc0 ? hc0 : 4;

  // Oversubscribe enough to encourage preemption in the tiny commit-to-park
  // window, but cap the total thread count so a correct implementation remains
  // comfortably inside the requested runtime.
  const int workers = static_cast<int>(std::min<unsigned>(128, std::max<unsigned>(8, hc * 4)));
  const int notifiers = static_cast<int>(std::min<unsigned>(64, std::max<unsigned>(4, hc * 2)));

  constexpr int MAX_ROUNDS = 20000;
  const auto global_deadline = clock::now() + std::chrono::seconds(22);
  const auto round_timeout = std::chrono::seconds(3);

  tf::NonblockingNotifier notifier(static_cast<size_t>(workers));

  std::atomic<int> tokens{0};

  std::atomic<int> start_round{0};
  std::atomic<int> commit_round{0};
  std::atomic<int> notify_round{0};

  std::atomic<int> precommit_count{0};
  std::atomic<int> done_count{0};

  std::atomic<int> next_notify{0};
  std::atomic<int> notify_done{0};

  std::atomic<bool> stop{false};

  std::vector<std::thread> worker_threads;
  worker_threads.reserve(static_cast<size_t>(workers));

  for(int wid = 0; wid < workers; ++wid) {
    worker_threads.emplace_back([&, wid] {
      int seen = 0;

      for(;;) {
        int r = start_round.load(std::memory_order_acquire);
        while(r == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
          r = start_round.load(std::memory_order_acquire);
        }

        seen = r;

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // Normal optimistic predicate check.
        if(try_take(tokens)) {
          done_count.fetch_add(1, std::memory_order_release);
          continue;
        }

        notifier.prepare_wait(static_cast<size_t>(wid));

        // Required second predicate check after prepare_wait.
        if(try_take(tokens)) {
          notifier.cancel_wait(static_cast<size_t>(wid));
          done_count.fetch_add(1, std::memory_order_release);
          continue;
        }

        precommit_count.fetch_add(1, std::memory_order_release);

        while(commit_round.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            notifier.cancel_wait(static_cast<size_t>(wid));
            return;
          }
          tiny_pause(64);
          std::this_thread::yield();
        }

        notifier.commit_wait(static_cast<size_t>(wid));

        // A corresponding token was published before the notification.  If a
        // lost wakeup occurs, the stuck waiter never reaches this point and one
        // token remains unconsumed.
        for(;;) {
          if(try_take(tokens)) {
            break;
          }
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        done_count.fetch_add(1, std::memory_order_release);
      }
    });
  }

  std::vector<std::thread> notifier_threads;
  notifier_threads.reserve(static_cast<size_t>(notifiers));

  for(int tid = 0; tid < notifiers; ++tid) {
    (void)tid;
    notifier_threads.emplace_back([&] {
      int seen = 0;

      for(;;) {
        int r = notify_round.load(std::memory_order_acquire);
        while(r == seen) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          tiny_pause(64);
          std::this_thread::yield();
          r = notify_round.load(std::memory_order_acquire);
        }

        seen = r;

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        for(;;) {
          int k = next_notify.fetch_add(1, std::memory_order_acq_rel);
          if(k >= workers) {
            break;
          }
          notifier.notify_one();
          notify_done.fetch_add(1, std::memory_order_release);
        }
      }
    });
  }

  int last_done = 0;
  auto last_progress = clock::now();

  for(int r = 1; r <= MAX_ROUNDS && clock::now() < global_deadline; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    tokens.store(0, std::memory_order_release);
    precommit_count.store(0, std::memory_order_release);
    done_count.store(0, std::memory_order_release);
    next_notify.store(0, std::memory_order_release);
    notify_done.store(0, std::memory_order_release);

    last_done = 0;
    last_progress = clock::now();

    start_round.store(r, std::memory_order_release);

    const auto prep_deadline = clock::now() + round_timeout;
    while(precommit_count.load(std::memory_order_acquire) < workers) {
      if(clock::now() > prep_deadline) {
        fail("workers did not all reach the prepared wait state");
      }
      std::this_thread::yield();
    }

    // Publish all work before notifications, as required by the notifier
    // protocol.
    tokens.store(workers, std::memory_order_release);

    // Release workers into commit_wait first, then start the notification
    // storm after a swept short delay.  Different delays cover different CPU
    // scheduling and cache-timing cases.
    commit_round.store(r, std::memory_order_release);

    switch(r & 15) {
      case 0:  break;
      case 1:  tiny_pause(1); break;
      case 2:  tiny_pause(2); break;
      case 3:  tiny_pause(4); break;
      case 4:  tiny_pause(8); break;
      case 5:  tiny_pause(16); break;
      case 6:  tiny_pause(32); break;
      case 7:  tiny_pause(64); break;
      case 8:  tiny_pause(128); break;
      case 9:  tiny_pause(256); break;
      case 10: tiny_pause(512); break;
      case 11: tiny_pause(1024); break;
      case 12: std::this_thread::yield(); break;
      case 13: tiny_pause(64); std::this_thread::yield(); break;
      case 14: tiny_pause(256); std::this_thread::yield(); break;
      case 15: std::this_thread::sleep_for(std::chrono::microseconds(1)); break;
    }

    notify_round.store(r, std::memory_order_release);

    const auto round_deadline = clock::now() + round_timeout;

    for(;;) {
      const int d = done_count.load(std::memory_order_acquire);

      if(d == workers) {
        break;
      }

      if(d != last_done) {
        last_done = d;
        last_progress = clock::now();
      }

      if(clock::now() > round_deadline ||
         clock::now() - last_progress > std::chrono::milliseconds(1200)) {
        const int nd = notify_done.load(std::memory_order_acquire);
        const int tk = tokens.load(std::memory_order_acquire);
        const size_t nw = notifier.num_waiters();

        std::fprintf(
          stderr,
          "stalled in round %d: done=%d/%d notify_done=%d/%d tokens=%d num_waiters=%zu\n",
          r, d, workers, nd, workers, tk, nw
        );

        if(nd >= workers && tk > 0) {
          fail("lost wakeup: all notifications issued but a token remains and a waiter did not finish");
        }
        fail("round made no progress after notifications");
      }

      std::this_thread::yield();
    }

    const auto notify_deadline = clock::now() + round_timeout;
    while(notify_done.load(std::memory_order_acquire) < workers) {
      if(clock::now() > notify_deadline) {
        fail("notifier threads did not complete the notification quota");
      }
      std::this_thread::yield();
    }

    if(tokens.load(std::memory_order_acquire) != 0) {
      fail("round completed with leftover tokens");
    }
  }

  stop.store(true, std::memory_order_release);
  start_round.fetch_add(1, std::memory_order_acq_rel);
  commit_round.fetch_add(1, std::memory_order_acq_rel);
  notify_round.fetch_add(1, std::memory_order_acq_rel);

  for(auto& t : worker_threads) {
    t.join();
  }

  for(auto& t : notifier_threads) {
    t.join();
  }

  return 0;
}

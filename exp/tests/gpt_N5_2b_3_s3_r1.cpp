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

static inline void busy_pause(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

int main() {
  const unsigned hc0 = std::thread::hardware_concurrency();
  const size_t hc = hc0 == 0 ? 4u : hc0;

  // Use many persistent waiters.  Oversubscription increases the chance that a
  // waiter is descheduled in the tiny window after publishing itself on the
  // notifier stack and before actually parking.
  size_t N = hc * 8;
  if(N < 64) {
    N = 64;
  }
  if(N > 256) {
    N = 256;
  }

  constexpr int MAX_ROUNDS = 100000;
  const auto overall_deadline =
    std::chrono::steady_clock::now() + std::chrono::seconds(21);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> round {0};
  std::atomic<int> go {0};
  std::atomic<int> predicate_epoch {0};
  std::atomic<int> ready {0};
  std::atomic<int> done {0};

  std::vector<std::thread> workers;
  workers.reserve(N);

  for(size_t wid = 0; wid < N; ++wid) {
    workers.emplace_back([&, wid] {
      int local_round = 0;

      for(;;) {
        int r = round.load(std::memory_order_acquire);
        while(r == local_round) {
          round.wait(r, std::memory_order_relaxed);
          r = round.load(std::memory_order_acquire);
        }

        if(r < 0) {
          return;
        }

        local_round = r;

        if(predicate_epoch.load(std::memory_order_acquire) >= r) {
          fail("predicate was already true before prepare_wait");
        }

        notifier.prepare_wait(wid);

        if(predicate_epoch.load(std::memory_order_acquire) >= r) {
          notifier.cancel_wait(wid);
          fail("predicate became true before the controlled commit point");
        }

        ready.fetch_add(1, std::memory_order_acq_rel);

        int g = go.load(std::memory_order_acquire);
        while(g < r) {
          go.wait(g, std::memory_order_relaxed);
          g = go.load(std::memory_order_acquire);
        }

        // The controller stores predicate_epoch=r before releasing this gate.
        // A correct notifier must not lose the following notification even if
        // it races with the internal transition from "published on stack" to
        // "actually parked".
        notifier.commit_wait(wid);

        if(predicate_epoch.load(std::memory_order_acquire) < r) {
          fail("commit_wait returned while predicate was still false");
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  for(int r = 1;
      r <= MAX_ROUNDS && std::chrono::steady_clock::now() < overall_deadline;
      ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    ready.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);
    go.store(r - 1, std::memory_order_release);

    // Start the next round with the predicate false for this round.
    // The previous round left predicate_epoch == r-1.
    if(predicate_epoch.load(std::memory_order_acquire) != r - 1) {
      fail("test bookkeeping error: unexpected predicate epoch");
    }

    round.store(r, std::memory_order_release);
    round.notify_all();

    const auto ready_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);

    while(ready.load(std::memory_order_acquire) < static_cast<int>(N)) {
      if(std::chrono::steady_clock::now() >= ready_deadline) {
        fail("not all waiters reached the prepared state");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    // Make the predicate true before notifying, as required by the protocol.
    predicate_epoch.store(r, std::memory_order_release);

    // Release all waiters into commit_wait.  The old test notified before this
    // point and therefore mostly exercised the prewaiter-epoch path.  This test
    // deliberately notifies after release, trying to catch waiters after they
    // have linked themselves into the stack but before _park observes/signals
    // the state correctly.
    go.store(r, std::memory_order_release);
    go.notify_all();

    // Vary the timing from round to round.  Waiting until a few waiters report
    // kWaiting avoids the common uninteresting case where notify_all runs while
    // everyone is still merely a prewaiter; at the same time many other waiters
    // are typically still in or near commit_wait.
    size_t threshold = 0;
    switch(r % 10) {
      case 0: threshold = 0; break;
      case 1: threshold = 1; break;
      case 2: threshold = 2; break;
      case 3: threshold = 4; break;
      case 4: threshold = N / 32 + 1; break;
      case 5: threshold = N / 16 + 1; break;
      case 6: threshold = N / 8 + 1; break;
      case 7: threshold = N / 4 + 1; break;
      case 8: threshold = 1; std::this_thread::yield(); break;
      case 9: threshold = 1; busy_pause(static_cast<unsigned>((r * 97) & 4095)); break;
    }

    if(threshold > N) {
      threshold = N;
    }

    if(threshold != 0) {
      const auto spin_deadline =
        std::chrono::steady_clock::now() + std::chrono::microseconds(1500);

      while(notifier.num_waiters() < threshold &&
            std::chrono::steady_clock::now() < spin_deadline) {
        if((r & 1) == 0) {
          busy_pause(64);
        }
        else {
          std::this_thread::yield();
        }
      }
    }
    else {
      busy_pause(static_cast<unsigned>((r * 131) & 2047));
    }

    // Mix notify_one and notify_all.  notify_one repeatedly creates many
    // chances to pop a just-committed waiter; notify_all is the cleanup that
    // makes the test correct for a correct implementation.
    switch(r % 4) {
      case 0:
        notifier.notify_all();
        break;

      case 1:
        for(size_t k = 0; k < N; ++k) {
          notifier.notify_one();
          if((k & 7) == 0) {
            busy_pause(static_cast<unsigned>((r + k) & 127));
          }
        }
        notifier.notify_all();
        break;

      case 2:
        for(size_t k = 0; k < N; ++k) {
          notifier.notify_one();
          if((k & 3) == 0) {
            std::this_thread::yield();
          }
        }
        notifier.notify_all();
        break;

      case 3:
        notifier.notify_all();
        for(size_t k = 0; k < N / 4 + 1; ++k) {
          notifier.notify_one();
          busy_pause(static_cast<unsigned>((r * 17 + k) & 63));
        }
        notifier.notify_all();
        break;
    }

    const auto done_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);

    while(done.load(std::memory_order_acquire) < static_cast<int>(N)) {
      if(std::chrono::steady_clock::now() >= done_deadline) {
        fail("lost wakeup: waiter did not return after notification racing with commit_wait");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }

    if(notifier.num_waiters() != 0) {
      fail("notifier retained waiters after all workers completed the round");
    }
  }

  round.store(-1, std::memory_order_release);
  round.notify_all();

  for(auto& t : workers) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier retained waiters at test shutdown");
  }

  return 0;
}

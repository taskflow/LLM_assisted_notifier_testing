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

using Clock = std::chrono::steady_clock;

template <typename Pred>
bool wait_until(Pred&& pred, Clock::time_point deadline) {
  while (!pred()) {
    if (Clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  return true;
}

void pause_iters(unsigned n) {
  for (unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

}  // namespace

int main() {
  // The earlier test waited until num_waiters() == N before notifying.
  // That accidentally avoids the vulnerable interval: num_waiters() only
  // observes waiters after commit_wait has stored kWaiting.  The lost-wakeup
  // race is between publishing the waiter on the internal stack and the later
  // kWaiting store.  This test deliberately notifies while threads are moving
  // from prepared/prewait state into committed wait state.
  constexpr int N = 64;
  constexpr int MAX_ROUNDS = 200000;

  tf::NonblockingNotifier notifier(static_cast<size_t>(N));

  std::atomic<int> round{-1};
  std::atomic<int> go{-1};
  std::atomic<int> prepared{0};
  std::atomic<int> done{0};
  std::atomic<bool> stop{false};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for (int tid = 0; tid < N; ++tid) {
    threads.emplace_back([&, tid] {
      int seen = -1;

      for (;;) {
        int r = round.load(std::memory_order_acquire);
        while (r == seen) {
          if (stop.load(std::memory_order_acquire)) {
            return;
          }
          round.wait(r, std::memory_order_relaxed);
          r = round.load(std::memory_order_acquire);
        }

        if (stop.load(std::memory_order_acquire)) {
          return;
        }

        seen = r;

        notifier.prepare_wait(static_cast<size_t>(tid));
        prepared.fetch_add(1, std::memory_order_acq_rel);

        // Spin instead of using atomic::wait here.  We want all workers to
        // enter commit_wait very close to the notifier call.
        while (go.load(std::memory_order_acquire) != r) {
          pause_iters(32);
        }

        notifier.commit_wait(static_cast<size_t>(tid));

        int after = done.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (after > N) {
          fail("more completions than waiter threads");
        }
      }
    });
  }

  const auto global_deadline = Clock::now() + std::chrono::seconds(20);

  int r = 0;
  for (; r < MAX_ROUNDS && Clock::now() < global_deadline; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);

    if (notifier.num_waiters() != 0) {
      fail("waiters left over before starting round");
    }

    prepared.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);
    go.store(-1, std::memory_order_release);

    round.store(r, std::memory_order_release);
    round.notify_all();

    if (!wait_until([&] {
          return prepared.load(std::memory_order_acquire) == N;
        }, Clock::now() + std::chrono::seconds(3))) {
      fail("timeout waiting for all workers to enter prewait state");
    }

    if (done.load(std::memory_order_acquire) != 0) {
      fail("worker completed before notification");
    }

    go.store(r, std::memory_order_release);

    // Mix several timing strategies.  Some rounds notify after observing a
    // small number of fully parked waiters, leaving the rest racing through
    // commit_wait.  Other rounds use calibrated short busy delays after the
    // release gate.  Both patterns avoid the old test's mistake of waiting
    // until every waiter is safely in kWaiting state.
    const int mode = r % 12;

    if (mode < 6) {
      size_t target = 1;
      switch (mode) {
        case 0: target = 1; break;
        case 1: target = 2; break;
        case 2: target = 4; break;
        case 3: target = 8; break;
        case 4: target = 16; break;
        default: target = 32; break;
      }
      if (target >= static_cast<size_t>(N)) {
        target = static_cast<size_t>(N - 1);
      }

      for (int spin = 0; spin < 5000; ++spin) {
        if (notifier.num_waiters() >= target) {
          break;
        }
        pause_iters(16);
      }
    }
    else {
      unsigned x = static_cast<unsigned>(r) * 1103515245u + 12345u;
      unsigned delay = (x >> 8) & 0x3fffU;

      switch (mode) {
        case 6:
          pause_iters(delay & 0xffU);
          break;
        case 7:
          pause_iters(delay & 0x3ffU);
          break;
        case 8:
          pause_iters(delay & 0xfffU);
          break;
        case 9:
          pause_iters(delay);
          break;
        case 10:
          std::this_thread::yield();
          pause_iters(delay & 0x7ffU);
          break;
        default:
          pause_iters(delay & 0x1ffU);
          std::this_thread::yield();
          break;
      }
    }

    if (done.load(std::memory_order_acquire) != 0) {
      fail("worker completed before notification after commit race was opened");
    }

    notifier.notify_all();

    if (!wait_until([&] {
          int n = done.load(std::memory_order_acquire);
          if (n > N) {
            fail("too many workers completed");
          }
          return n == N;
        }, Clock::now() + std::chrono::seconds(3))) {
      fail("timeout after notify_all; probable lost wakeup in commit/park race");
    }

    if (notifier.num_waiters() != 0) {
      fail("round ended with committed waiters still present");
    }
  }

  stop.store(true, std::memory_order_release);
  round.store(r + 1, std::memory_order_release);
  round.notify_all();

  for (auto& t : threads) {
    t.join();
  }

  return 0;
}

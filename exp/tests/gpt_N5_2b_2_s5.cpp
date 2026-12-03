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

void polite_spin(unsigned& k) {
  if ((++k & 63u) == 0u) {
    std::this_thread::yield();
  }
}

void timing_pause(int kind) {
  switch (kind) {
    case 0:
      break;
    case 1:
      for (int i = 0; i < 64; ++i) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
      break;
    case 2:
      for (int i = 0; i < 512; ++i) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
      break;
    case 3:
      for (int i = 0; i < 4096; ++i) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
      break;
    case 4:
      std::this_thread::yield();
      break;
    case 5:
      std::this_thread::yield();
      std::this_thread::yield();
      break;
    case 6:
      std::this_thread::sleep_for(std::chrono::microseconds(1));
      break;
    default:
      std::this_thread::sleep_for(std::chrono::microseconds(10));
      break;
  }
}

bool wait_count_until(
  const std::atomic<size_t>& counter,
  size_t target,
  std::chrono::steady_clock::time_point deadline
) {
  unsigned spin = 0;
  while (counter.load(std::memory_order_acquire) < target) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    polite_spin(spin);
  }
  return true;
}

size_t target_for_round(size_t n, int round) {
  size_t t = 1;
  switch (round % 10) {
    case 0: t = n; break;
    case 1: t = n > 1 ? n - 1 : 1; break;
    case 2: t = (n * 7) / 8; break;
    case 3: t = (n * 3) / 4; break;
    case 4: t = (n * 5) / 8; break;
    case 5: t = n / 2; break;
    case 6: t = n / 3; break;
    case 7: t = n / 4; break;
    case 8: t = n / 8; break;
    default: t = 1; break;
  }
  return t == 0 ? 1 : t;
}

}  // namespace

int main() {
  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) {
    hc = 8;
  }

  size_t N = static_cast<size_t>(hc) * 8u;
  if (N < 64) {
    N = 64;
  }
  if (N > 512) {
    N = 512;
  }

  constexpr int MAX_ROUNDS = 100000;
  constexpr int STOP_PHASE = 1000000000;

  tf::NonblockingNotifier notifier(N);

  std::atomic<bool> go {false};
  std::atomic<bool> stop {false};
  std::atomic<int> phase {0};

  std::atomic<size_t> ready {0};
  std::atomic<size_t> about_to_commit {0};
  std::atomic<size_t> done {0};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for (size_t wid = 0; wid < N; ++wid) {
    threads.emplace_back([&, wid] {
      for (int r = 1; r <= MAX_ROUNDS; ++r) {
        if (stop.load(std::memory_order_acquire)) {
          return;
        }

        ready.fetch_add(1, std::memory_order_acq_rel);

        unsigned spin = 0;
        while (phase.load(std::memory_order_acquire) < r) {
          if (stop.load(std::memory_order_acquire)) {
            return;
          }
          polite_spin(spin);
        }

        if (stop.load(std::memory_order_acquire)) {
          return;
        }

        if (!go.load(std::memory_order_seq_cst)) {
          notifier.prepare_wait(wid);

          if (go.load(std::memory_order_seq_cst)) {
            notifier.cancel_wait(wid);
          }
          else {
            about_to_commit.fetch_add(1, std::memory_order_acq_rel);
            notifier.commit_wait(wid);
          }
        }

        if (!go.load(std::memory_order_seq_cst)) {
          fail("wait returned before the predicate became true");
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  const auto test_start = std::chrono::steady_clock::now();
  const auto soft_end = test_start + std::chrono::seconds(22);
  const auto hard_end = test_start + std::chrono::seconds(24);

  for (int r = 1; r <= MAX_ROUNDS; ++r) {
    if (std::chrono::steady_clock::now() >= soft_end) {
      break;
    }

    const size_t ready_target = static_cast<size_t>(r) * N;
    if (!wait_count_until(ready, ready_target, soft_end)) {
      break;
    }

    go.store(false, std::memory_order_seq_cst);

    const size_t about_base = static_cast<size_t>(r - 1) * N;
    const size_t done_base = static_cast<size_t>(r - 1) * N;
    const size_t arm_target = about_base + target_for_round(N, r);

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    phase.store(r, std::memory_order_release);

    auto arm_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    if (arm_deadline > soft_end) {
      arm_deadline = soft_end;
    }

    (void)wait_count_until(about_to_commit, arm_target, arm_deadline);

    timing_pause((r / 10) % 8);

    go.store(true, std::memory_order_seq_cst);
    notifier.notify_all();

    auto done_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    if (done_deadline > hard_end) {
      done_deadline = hard_end;
    }

    if (!wait_count_until(done, done_base + N, done_deadline)) {
      fail("not all waiters returned after notify_all (possible lost wakeup)");
    }
  }

  stop.store(true, std::memory_order_release);
  phase.store(STOP_PHASE, std::memory_order_release);

  for (auto& t : threads) {
    t.join();
  }

  return 0;
}

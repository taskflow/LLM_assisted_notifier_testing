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

struct Lane {
  tf::NonblockingNotifier notifier;
  std::atomic<int> token;
  std::atomic<int> stage;       // 0 active, 1 before prepare, 2 prewait, 3 committed
  std::atomic<unsigned long long> consumed;
  std::atomic<bool> stop;
  std::thread th;

  Lane() : notifier(1), token(0), stage(0), consumed(0), stop(false) {}
};

static void worker(Lane* lane) {
  for (;;) {
    if (lane->token.exchange(0, std::memory_order_seq_cst) == 1) {
      lane->stage.store(0, std::memory_order_release);
      lane->consumed.fetch_add(1, std::memory_order_seq_cst);
      continue;
    }

    if (lane->stop.load(std::memory_order_seq_cst)) {
      lane->stage.store(0, std::memory_order_release);
      return;
    }

    lane->stage.store(1, std::memory_order_release);

    // Enlarge the window after the first failed predicate check but before
    // prepare_wait publishes the prewaiter.
    unsigned long long c = lane->consumed.load(std::memory_order_relaxed);
    for (int k = 0; k < 3 + int(c & 3); ++k) {
      std::this_thread::yield();
    }

    if (lane->stop.load(std::memory_order_seq_cst)) {
      lane->stage.store(0, std::memory_order_release);
      return;
    }

    lane->notifier.prepare_wait(0);
    lane->stage.store(2, std::memory_order_release);

    // Enlarge the prewait window, where notify_one should either advance the
    // epoch or the waiter should observe the predicate and cancel.
    for (int k = 0; k < 12 + int(c & 7); ++k) {
      if (lane->token.load(std::memory_order_seq_cst) == 1 ||
          lane->stop.load(std::memory_order_seq_cst)) {
        break;
      }
      std::this_thread::yield();
    }

    if (lane->token.load(std::memory_order_seq_cst) == 1 ||
        lane->stop.load(std::memory_order_seq_cst)) {
      lane->notifier.cancel_wait(0);
      continue;
    }

    lane->stage.store(3, std::memory_order_release);
    lane->notifier.commit_wait(0);
    lane->stage.store(0, std::memory_order_release);
  }
}

static bool wait_for_stage(
  Lane& lane,
  int mode,
  std::chrono::steady_clock::time_point global_end
) {
  for (;;) {
    int s = lane.stage.load(std::memory_order_acquire);

    // mode 0: try to notify immediately after the worker announces it is
    //         about to prepare.
    // mode 1: try to notify after prepare_wait has published the prewaiter.
    // mode 2: any waiting phase, followed by a small randomized delay.
    if ((mode == 0 && s >= 1) ||
        (mode == 1 && s >= 2) ||
        (mode == 2 && s >= 1)) {
      return true;
    }

    if (std::chrono::steady_clock::now() >= global_end) {
      return false;
    }

    std::this_thread::yield();
  }
}

static bool wait_consumed(
  Lane& lane,
  unsigned long long target,
  std::chrono::steady_clock::time_point global_end
) {
  auto op_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  if (op_deadline > global_end) {
    op_deadline = global_end;
  }

  for (;;) {
    if (lane.consumed.load(std::memory_order_seq_cst) >= target) {
      return true;
    }

    // Strong lost-wakeup signature for a single-waiter lane: work is available,
    // notify_one has already returned, and the only waiter is committed asleep.
    if (lane.token.load(std::memory_order_seq_cst) == 1 &&
        lane.notifier.num_waiters() == 1) {
      auto stable_until = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
      bool stable = true;
      while (std::chrono::steady_clock::now() < stable_until) {
        if (lane.consumed.load(std::memory_order_seq_cst) >= target) {
          return true;
        }
        if (lane.token.load(std::memory_order_seq_cst) != 1 ||
            lane.notifier.num_waiters() != 1) {
          stable = false;
          break;
        }
        std::this_thread::yield();
      }
      if (stable &&
          lane.consumed.load(std::memory_order_seq_cst) < target &&
          lane.token.load(std::memory_order_seq_cst) == 1 &&
          lane.notifier.num_waiters() == 1) {
        fail("lost wakeup: token is available while the only waiter is parked");
      }
    }

    auto now = std::chrono::steady_clock::now();
    if (now >= op_deadline) {
      fail("notified token was not consumed before timeout");
    }
    if (now >= global_end) {
      return false;
    }

    std::this_thread::yield();
  }
}

int main() {
  constexpr int MAX_LANES = 8;
  constexpr int ROUNDS = 160;
  constexpr int OPS_PER_ROUND = 96;

  unsigned hc = std::thread::hardware_concurrency();
  int lanes = hc == 0 ? 4 : static_cast<int>(hc);
  if (lanes < 2) lanes = 2;
  if (lanes > MAX_LANES) lanes = MAX_LANES;

  Lane lane[MAX_LANES];

  for (int i = 0; i < lanes; ++i) {
    lane[i].th = std::thread(worker, &lane[i]);
  }

  auto global_end = std::chrono::steady_clock::now() + std::chrono::seconds(23);

  for (int r = 0; r < ROUNDS; ++r) {
    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    for (int op = 0; op < OPS_PER_ROUND; ++op) {
      if (std::chrono::steady_clock::now() >= global_end) {
        goto done;
      }

      unsigned long long target[MAX_LANES];

      for (int i = 0; i < lanes; ++i) {
        if (lane[i].token.load(std::memory_order_seq_cst) != 0) {
          fail("internal test error: previous token still present");
        }

        int mode = (r + op + i) % 3;
        if (!wait_for_stage(lane[i], mode, global_end)) {
          goto done;
        }

        if (mode == 2) {
          int delay = 1 + ((r * 17 + op * 5 + i) & 7);
          for (int k = 0; k < delay; ++k) {
            std::this_thread::yield();
          }
        }

        target[i] = lane[i].consumed.load(std::memory_order_seq_cst) + 1;
        lane[i].token.store(1, std::memory_order_seq_cst);
        lane[i].notifier.notify_one();
      }

      for (int i = 0; i < lanes; ++i) {
        if (!wait_consumed(lane[i], target[i], global_end)) {
          goto done;
        }
      }
    }
  }

done:
  for (int i = 0; i < lanes; ++i) {
    lane[i].stop.store(true, std::memory_order_seq_cst);
    lane[i].notifier.notify_all();
  }

  for (int i = 0; i < lanes; ++i) {
    if (lane[i].th.joinable()) {
      lane[i].th.join();
    }
  }

  return 0;
}

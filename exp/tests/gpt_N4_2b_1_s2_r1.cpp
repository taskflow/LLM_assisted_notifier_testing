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

using Clock = std::chrono::steady_clock;

static constexpr int NOTIFIER_SIZE = 8;
static constexpr int MAX_ROUNDS = 200;
static constexpr auto WAIT_TIMEOUT = std::chrono::seconds(5);

struct Shared {
  explicit Shared(size_t n) : notifier(n) {}

  tf::NonblockingNotifier notifier;

  // Round protocol:
  //   main sets predicate=false, stage=0, commit_round=-1, then publishes round.
  //   worker calls prepare_wait(), rechecks predicate=false, then publishes stage=1.
  //   main sets predicate=true and notifies while worker is still pre-waiting.
  //   main publishes commit_round=round, allowing worker to call commit_wait().
  //   a correct notifier makes commit_wait() return immediately.
  std::atomic<int> round{-1};
  std::atomic<int> commit_round{-1};
  std::atomic<int> stage{0};        // 0 idle, 1 prepared+predicate-rechecked, 2 commit returned
  std::atomic<bool> predicate{false};
  std::atomic<bool> stop{false};
};

static void spin_once() {
  std::this_thread::yield();
}

static void wait_until_stage(Shared& s, int expected, const char* timeout_reason) {
  const auto deadline = Clock::now() + WAIT_TIMEOUT;

  while(true) {
    const int st = s.stage.load(std::memory_order_acquire);

    if(st == expected) {
      return;
    }

    if(expected == 1 && st == 2) {
      fail("worker passed commit point before notification was armed");
    }

    if(Clock::now() > deadline) {
      fail(timeout_reason);
    }

    spin_once();
  }
}

static void wait_until_commit_returned(Shared& s) {
  const auto deadline = Clock::now() + WAIT_TIMEOUT;

  while(true) {
    const int st = s.stage.load(std::memory_order_acquire);

    if(st == 2) {
      return;
    }

    // In this test the notification is deliberately issued while the worker is
    // still in the pre-wait phase.  A correct implementation must not let the
    // subsequent commit_wait park as a committed waiter.
    if(s.notifier.num_waiters() != 0) {
      fail("waiter parked even though notification already consumed its pre-wait");
    }

    if(Clock::now() > deadline) {
      fail("commit_wait did not return after notification during pre-wait");
    }

    spin_once();
  }
}

static void worker(Shared& s) {
  int last_round = -1;

  while(true) {
    int r = s.round.load(std::memory_order_acquire);

    while(r == last_round) {
      if(s.stop.load(std::memory_order_acquire)) {
        return;
      }
      spin_once();
      r = s.round.load(std::memory_order_acquire);
    }

    if(s.stop.load(std::memory_order_acquire)) {
      return;
    }

    last_round = r;

    if(s.predicate.load(std::memory_order_acquire)) {
      fail("predicate was true at the start of a round");
    }

    s.notifier.prepare_wait(0);

    // Required notifier usage pattern: recheck predicate after prepare_wait().
    // The main thread is not allowed to notify until stage becomes 1, so this
    // must still be false.
    if(s.predicate.load(std::memory_order_acquire)) {
      s.notifier.cancel_wait(0);
      fail("predicate changed before the test armed the pre-wait race");
    }

    s.stage.store(1, std::memory_order_release);

    // Stay in the vulnerable pre-wait/commit gap until the notifier has already
    // been called.  This makes the race deterministic instead of hoping the OS
    // schedules the threads in the right order.
    while(s.commit_round.load(std::memory_order_acquire) != r) {
      spin_once();
    }

    s.notifier.commit_wait(0);

    if(!s.predicate.load(std::memory_order_acquire)) {
      fail("commit_wait returned before predicate was set");
    }

    s.stage.store(2, std::memory_order_release);
  }
}

static void run_round(Shared& s, int r) {
  std::fprintf(stderr, "ROUND %d\n", r);
  std::fflush(stderr);

  if(s.notifier.num_waiters() != 0) {
    fail("waiters remained before starting next round");
  }

  s.predicate.store(false, std::memory_order_release);
  s.stage.store(0, std::memory_order_release);
  s.commit_round.store(-1, std::memory_order_release);
  s.round.store(r, std::memory_order_release);

  wait_until_stage(
    s,
    1,
    "timeout waiting for worker to enter prepared pre-wait state"
  );

  if(s.notifier.num_waiters() != 0) {
    fail("worker became a committed waiter before commit gate opened");
  }

  // This is the important part missing from the original test: notify while the
  // waiter is after prepare_wait()+predicate-recheck but before commit_wait().
  s.predicate.store(true, std::memory_order_release);

  switch(r % 4) {
    case 0:
      s.notifier.notify_one();
      break;
    case 1:
      s.notifier.notify_n(1);
      break;
    case 2:
      s.notifier.notify_all();
      break;
    case 3:
      s.notifier.notify_n(2);
      break;
  }

  s.commit_round.store(r, std::memory_order_release);

  wait_until_commit_returned(s);

  if(s.notifier.num_waiters() != 0) {
    fail("waiters remained after commit_wait returned");
  }
}

int main() {
  Shared s(NOTIFIER_SIZE);

  std::thread t(worker, std::ref(s));

  const auto global_deadline = Clock::now() + std::chrono::seconds(22);

  for(int r = 0; r < MAX_ROUNDS; ++r) {
    if(Clock::now() > global_deadline) {
      break;
    }
    run_round(s, r);
  }

  s.stop.store(true, std::memory_order_release);
  s.round.store(MAX_ROUNDS + 1, std::memory_order_release);

  t.join();

  if(s.notifier.num_waiters() != 0) {
    fail("waiters remained at shutdown");
  }

  return 0;
}

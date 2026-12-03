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

// ---------------------------------------------------------------------------
// Test: interleave a notification into the prepare_wait() -> commit_wait()
//       window of a single waiter.
//
// Protocol guarantee under test:
//   if notify_*() is called strictly AFTER prepare_wait() returned, the waiter
//   must never block forever; either
//     (a) the notifier consumes the pre-wait ticket (epoch bump) and
//         commit_wait()/cancel_wait() returns immediately, or
//     (b) the waiter reaches the stack first and the notifier unparks it.
//
// Therefore a waiter that is still inside commit_wait()/cancel_wait() long
// after the notification completed is a genuine bug (lost wake-up, or a
// livelock in the epoch/ticket comparison of commit_wait()).
// ---------------------------------------------------------------------------

namespace {

volatile unsigned g_sink = 0;

inline void spin_delay(unsigned n) {
  for (unsigned i = 0; i < n; ++i) {
    g_sink = g_sink + 1;                // volatile: the loop cannot be removed
  }
}

struct Shared {
  tf::NonblockingNotifier* nb {nullptr};
  std::atomic<int> predicate     {0};
  std::atomic<int> prepared      {0};
  std::atomic<int> waiter_done   {0};
  std::atomic<int> notifier_done {0};
};

}  // namespace

int main() {

  using clk = std::chrono::steady_clock;

  const int  MAX_ROUNDS      = 4000;
  const auto GLOBAL_BUDGET   = std::chrono::seconds(15);
  const auto ROUND_TIMEOUT   = std::chrono::milliseconds(500);

  const auto t_start = clk::now();

  for (int r = 1; r <= MAX_ROUNDS; ++r) {

    if (clk::now() - t_start > GLOBAL_BUDGET) {
      break;                            // stay well inside the time limit
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    // Everything the threads touch lives on the heap, so that a fail()/exit()
    // while the threads are still running can never race with dead stack.
    Shared* S = new Shared();
    S->nb = new tf::NonblockingNotifier(2);   // only waiter id 0 is used

    const int      notify_kind = r % 3;                       // 0,1,2
    const bool     recheck     = ((r / 3) % 2) == 0;          // exercise cancel path too
    const unsigned delay       = static_cast<unsigned>((r * 37u) % 2048u);

    // ---------------- waiter ----------------
    std::thread waiter([S, recheck, delay] {

      tf::NonblockingNotifier* nb = S->nb;

      // first (optimistic) predicate check: always false here
      if (S->predicate.load(std::memory_order_acquire) != 0) {
        S->waiter_done.store(1, std::memory_order_release);
        return;
      }

      nb->prepare_wait(0);

      // open the window: from now on the notifier is allowed to notify, and
      // whatever it does must not be able to lose our wake-up.
      S->prepared.store(1, std::memory_order_release);

      spin_delay(delay);                // slide the notification inside window

      if (recheck && S->predicate.load(std::memory_order_acquire) != 0) {
        // predicate became true -> abandon the wait
        nb->cancel_wait(0);
      }
      else {
        // predicate still looked false -> park; the notification that follows
        // prepare_wait() must release us.
        nb->commit_wait(0);
      }

      S->waiter_done.store(1, std::memory_order_release);
    });

    // ---------------- notifier ----------------
    std::thread notifier([S, notify_kind] {

      unsigned spins = 0;
      while (S->prepared.load(std::memory_order_acquire) == 0) {
        if (++spins > 4096u) {
          std::this_thread::yield();
          spins = 0;
        }
      }

      // publish the predicate before notifying, as the protocol requires
      S->predicate.store(1, std::memory_order_release);

      switch (notify_kind) {
        case 0:  S->nb->notify_one();  break;
        case 1:  S->nb->notify_n(1);   break;
        default: S->nb->notify_all();  break;
      }

      S->notifier_done.store(1, std::memory_order_release);
    });

    // ---------------- observer / watchdog ----------------
    bool ok = false;
    const auto t_round = clk::now();
    while (clk::now() - t_round < ROUND_TIMEOUT) {
      for (int i = 0; i < 512; ++i) {
        if (S->waiter_done.load(std::memory_order_acquire) != 0 &&
            S->notifier_done.load(std::memory_order_acquire) != 0) {
          ok = true;
          break;
        }
      }
      if (ok) break;
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }

    if (!ok) {
      const bool w = S->waiter_done.load(std::memory_order_acquire) != 0;
      const bool n = S->notifier_done.load(std::memory_order_acquire) != 0;
      // Deliberately no rescue notification: the guarantee above makes this
      // state impossible for a correct implementation.
      if (!n && w) {
        fail("notifier stuck: notify_*() issued while a thread sits between "
             "prepare_wait() and commit_wait() never completed");
      }
      if (!n && !w) {
        fail("both threads stuck: notify_*() interleaved into the "
             "prepare_wait() -> commit_wait() window deadlocked/livelocked");
      }
      fail("waiter stuck: a notification issued after prepare_wait() returned "
           "did not release commit_wait()/cancel_wait() (lost wake-up or "
           "livelock in the prepare_wait -> commit_wait window)");
    }

    waiter.join();
    notifier.join();

    if (S->nb->num_waiters() != 0) {
      fail("notifier still reports committed waiters after the waiter returned "
           "from commit_wait()/cancel_wait()");
    }

    // ~NonblockingNotifier() asserts that the pre-waiter count and the waiter
    // stack are back to their pristine values; a corrupted state trips it.
    delete S->nb;
    S->nb = nullptr;
    delete S;
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

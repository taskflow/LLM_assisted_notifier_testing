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

/*
Test strategy and parameter choices:

The lost-wakeup window in this style of notifier is the interval where a waiter
has advertised itself with prepare_wait, but has not yet actually entered the
atomic wait in commit_wait, while a notifier concurrently publishes work and
calls notify_one.  If the implementation lets the notification miss the waiter,
the waiter can remain asleep even though work is available.

To maximize pressure on that window without creating a test that is incorrect
for a valid implementation:

  - Use exactly one logical waiter and one logical notifier per trial.  This
    avoids ambiguity from multiple waiters racing to consume the same unit of
    work, so if work is published and the waiter does not finish promptly, that
    is evidence of a missed notification rather than ordinary competition.

  - Run many independent rounds.  Each round constructs fresh shared state and
    fresh threads so the prepare/notify/commit interleaving is repeatedly sampled.

  - Use an explicit hook between prepare_wait and commit_wait.  The waiter sets
    an atomic flag immediately after prepare_wait and before its second predicate
    check.  The notifier spins on that flag, then stores the predicate and calls
    notify_one.  This deliberately places the notification inside the classic
    race window.

  - Add small yields and a short spin delay around the window.  The yields help
    the notifier run after the waiter has prepared.  The spin delay keeps the
    waiter inside the vulnerable interval for long enough to make the unlucky
    interleaving common, while still bounding runtime tightly.

  - Bound every wait.  A correct implementation should complete each round very
    quickly.  If the waiter fails to consume the published item within the per
    round deadline, the test calls fail rather than hanging.  The total number of
    rounds and per-round deadline are chosen to stay well below 25 seconds in the
    worst case.

The test mirrors the documented usage pattern:

  if (predicate) act();
  prepare_wait();
  if (predicate) cancel_wait(), act();
  else commit_wait();

The predicate is an atomic integer "work" count.  The notifier publishes one
unit of work with release ordering, then calls notify_one.  The waiter checks the
predicate with acquire ordering.  This is intentionally conservative: failures
should not be attributable to a weak user predicate.
*/

namespace {

constexpr int ROUNDS = 4000;
constexpr auto ROUND_TIMEOUT = std::chrono::milliseconds(3);

void tiny_delay() {
  for(int i = 0; i < 200; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
  }
}

}  // namespace

int main() {
  using clock = std::chrono::steady_clock;

  for(int round = 0; round < ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);

    auto* notifier = new tf::AtomicNotifier(1);

    std::atomic<int> work{0};
    std::atomic<bool> prepared{false};
    std::atomic<bool> consumed{false};
    std::atomic<bool> waiter_started{false};

    std::thread waiter([&] {
      waiter_started.store(true, std::memory_order_release);

      if(work.load(std::memory_order_acquire) > 0) {
        work.fetch_sub(1, std::memory_order_acq_rel);
        consumed.store(true, std::memory_order_release);
        return;
      }

      notifier->prepare_wait(0);

      prepared.store(true, std::memory_order_release);

      /*
      Keep the waiter in the prepare/second-check/commit neighborhood.  A
      correct notifier must tolerate notification anywhere in this interval:
      either the second predicate check observes the work and cancels, or the
      commit path observes the notifier's epoch change / receives the wakeup.
      */
      std::this_thread::yield();
      tiny_delay();

      if(work.load(std::memory_order_acquire) > 0) {
        notifier->cancel_wait(0);
        work.fetch_sub(1, std::memory_order_acq_rel);
        consumed.store(true, std::memory_order_release);
        return;
      }

      notifier->commit_wait(0);

      if(work.load(std::memory_order_acquire) <= 0) {
        fail("waiter woke without the published work being visible");
      }

      work.fetch_sub(1, std::memory_order_acq_rel);
      consumed.store(true, std::memory_order_release);
    });

    std::thread notifier_thread([&] {
      while(!waiter_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      while(!prepared.load(std::memory_order_acquire)) {
#if defined(__x86_64__) || defined(__i386__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
      }

      /*
      Publish exactly one unit of work while the waiter is known to be in the
      advertised-but-not-yet-committed region, then issue exactly one wakeup.
      */
      work.store(1, std::memory_order_release);
      notifier->notify_one();
    });

    const auto deadline = clock::now() + ROUND_TIMEOUT;
    while(!consumed.load(std::memory_order_acquire) && clock::now() < deadline) {
      std::this_thread::yield();
    }

    if(!consumed.load(std::memory_order_acquire)) {
      fail("lost wakeup: waiter did not consume the published work before the round deadline");
    }

    waiter.join();
    notifier_thread.join();

    /*
    Some historical buggy implementations leave internal waiter accounting
    nonzero after a committed wait, which can make the destructor assert.  That
    bookkeeping issue is not what this test is trying to report, so deliberately
    leak the tiny per-round notifier object.  The process is short-lived and the
    total allocation is bounded.
    */
  }

  return 0;
}

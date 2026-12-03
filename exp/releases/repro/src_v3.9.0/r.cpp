// Deterministic lost wakeup in tf::NonblockingNotifierV2 (Taskflow v3.8-v3.11),
// using the release header unmodified. No adapter, no timing luck.
//
// Two waiters, each with its OWN predicate (work[0], work[1]).
// notify_all() turns "k pre-waiters" into "k signals", but a signal is not tied
// to a thread: a waiter that consumes one, re-enters pre-wait and commits again
// takes the signal meant for the other waiter, which then parks forever.
#include <thread>
#include <taskflow/utility/os.hpp>
#include <taskflow/core/error.hpp>
#include <taskflow/core/nonblocking_notifier.hpp>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

namespace tf {
// the notifier befriends tf::Executor; use that to reach its waiter array
class Executor {
 public:
  using NF = NonblockingNotifierV2;
  static NF::Waiter* w(NF& n, size_t i) { return &n._waiters[i]; }
};
}

int main() {
  using NF = tf::Executor::NF;
  NF nf(2);
  std::atomic<int> work[2] = {0, 0};
  auto* W0 = tf::Executor::w(nf, 0);
  auto* W1 = tf::Executor::w(nf, 1);

  // 1. waiter 1: prepare, check its predicate -> empty, decides to commit
  nf.prepare_wait(W1);
  bool w1_sees_work = work[1].load() > 0;              // false

  // 2. waiter 0: prepare
  nf.prepare_wait(W0);

  // 3. producer: work for waiter 1, then notify_all (the documented order)
  work[1].store(1);
  nf.notify_all();

  // 4. waiter 0 has no work: commit returns at once (spurious wake, allowed),
  //    it loops, prepares again, still no work, commits again -> returns again
  if (work[0].load() == 0) nf.commit_wait(W0);
  nf.prepare_wait(W0);
  if (work[0].load() == 0) nf.commit_wait(W0);
  // (waiter 0 would now wait a third time; it is not needed for the bug)
  nf.prepare_wait(W0);
  nf.cancel_wait(W0);

  // 5. waiter 1 commits, as decided in step 1
  std::atomic<bool> returned{false};
  std::thread t([&] { if (!w1_sees_work) nf.commit_wait(W1); returned = true; });

  auto t0 = std::chrono::steady_clock::now();
  while (!returned && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2))
    std::this_thread::sleep_for(std::chrono::milliseconds(10));

  if (!returned) {
    std::printf("LOST WAKEUP: waiter 1 parked with work[1]=%d pending, "
                "although notify_all() ran after the work was published\n", work[1].load());
    std::fflush(stdout);
    std::_Exit(1);   // thread is parked forever; don't join
  }
  t.join();
  std::printf("ok: waiter 1 returned\n");
  return 0;
}

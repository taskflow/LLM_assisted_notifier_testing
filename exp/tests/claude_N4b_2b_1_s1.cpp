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
// Lost-wakeup stress test for tf::NonblockingNotifier.
//
// Every round:
//   (1) spin until *all* worker threads are committed waiters (num_waiters()==N,
//       i.e. every waiter is parked in Waiter::kWaiting).  At that instant the
//       notifier is quiescent: no prewaiters, full stack, no thread running.
//   (2) issue exactly one notification of a known size
//       (notify_one / notify_n(k) / notify_all / k concurrent notify_one's).
//   (3) wait, with a timeout, for the expected number of wakeups.  A missing
//       wakeup (a thread stuck in commit_wait) shows up as the timeout.
//   (4) wait until the woken threads have re-committed, then assert that the
//       observed wakeup count is *exactly* the expected one (no extra/lost
//       waiters).
//
// The notifier is intentionally leaked so that std::exit() from fail() cannot
// run its destructor (or touch it) while worker threads are still alive.
// ---------------------------------------------------------------------------

using Clock = std::chrono::steady_clock;

namespace {

constexpr size_t NUM_WAITERS = 8;   // worker threads == notifier waiter slots
constexpr size_t NUM_HELPERS = 3;   // concurrent notifying threads (< NUM_WAITERS)

constexpr auto PHASE_TIMEOUT = std::chrono::milliseconds(4000);  // deadlock detector
constexpr auto TOTAL_BUDGET  = std::chrono::milliseconds(15000); // wall-clock bound
constexpr int  MAX_ROUNDS    = 4000;

tf::NonblockingNotifier* const g_nf = new tf::NonblockingNotifier(NUM_WAITERS);

std::atomic<bool>     g_stop_workers{false};
std::atomic<uint64_t> g_woke{0};
std::atomic<size_t>   g_workers_exited{0};

std::atomic<uint64_t> g_helper_gen{0};
std::atomic<uint64_t> g_helper_done{0};
std::atomic<size_t>   g_helper_active{0};
std::atomic<bool>     g_stop_helpers{false};
std::atomic<size_t>   g_helpers_exited{0};

char g_msg[256];

template <typename P>
bool spin_until(P p, Clock::duration timeout) {
  const auto deadline = Clock::now() + timeout;
  unsigned spins = 0;
  while(!p()) {
    if(Clock::now() >= deadline) {
      return p();  // one last chance before declaring a timeout
    }
    if(((++spins) & 0x3Fu) != 0u) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
  return true;
}

// A worker follows exactly the documented two-phase wait protocol.
void worker_main(size_t id) {
  while(!g_stop_workers.load(std::memory_order_acquire)) {
    g_nf->prepare_wait(id);
    if(g_stop_workers.load(std::memory_order_acquire)) {   // re-check predicate
      g_nf->cancel_wait(id);
      break;
    }
    g_nf->commit_wait(id);                                  // park
    g_woke.fetch_add(1, std::memory_order_seq_cst);         // count the wakeup
  }
  g_workers_exited.fetch_add(1, std::memory_order_release);
}

// Helper threads used to fire several notify_one() calls concurrently.
void helper_main(size_t id) {
  uint64_t seen = 0;
  for(;;) {
    g_helper_gen.wait(seen, std::memory_order_acquire);
    uint64_t g = g_helper_gen.load(std::memory_order_acquire);
    if(g == seen) {
      continue;
    }
    seen = g;
    if(g_stop_helpers.load(std::memory_order_acquire)) {
      break;
    }
    if(id < g_helper_active.load(std::memory_order_acquire)) {
      g_nf->notify_one();
    }
    g_helper_done.fetch_add(1, std::memory_order_seq_cst);
  }
  g_helpers_exited.fetch_add(1, std::memory_order_release);
}

bool all_committed() {
  return g_nf->num_waiters() == NUM_WAITERS;
}

} // namespace

int main() {

  std::vector<std::thread> workers;
  std::vector<std::thread> helpers;

  workers.reserve(NUM_WAITERS);
  helpers.reserve(NUM_HELPERS);

  for(size_t i=0; i<NUM_WAITERS; ++i) {
    workers.emplace_back(worker_main, i);
  }
  for(size_t i=0; i<NUM_HELPERS; ++i) {
    helpers.emplace_back(helper_main, i);
  }

  const auto start = Clock::now();

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    if(Clock::now() - start >= TOTAL_BUDGET) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    // ---- (1) force every thread into the committed waiter state -----------
    if(!spin_until(all_committed, PHASE_TIMEOUT)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: only %zu/%zu threads reached the committed waiter state "
        "within the timeout (a waiter is stuck in prepare_wait/commit_wait)",
        round, g_nf->num_waiters(), NUM_WAITERS);
      fail(g_msg);
    }

    // The notifier is now quiescent: every worker is parked, nobody is running
    // user code, so resetting the wakeup counter is race free.
    g_woke.store(0, std::memory_order_seq_cst);

    // ---- (2) issue exactly one notification of a known size ---------------
    uint64_t expected = 0;

    switch(round & 3) {

      case 0: {   // single wakeup
        expected = 1;
        g_nf->notify_one();
      } break;

      case 1: {   // partial wakeup: k in [1, NUM_WAITERS]
        size_t k = 1 + (static_cast<size_t>(round) / 4) % NUM_WAITERS;
        expected = k;   // k <= NUM_WAITERS, so exactly k waiters are woken
        g_nf->notify_n(k);
      } break;

      case 2: {   // broadcast
        expected = NUM_WAITERS;
        g_nf->notify_all();
      } break;

      default: {  // NUM_HELPERS concurrent notify_one() calls
        expected = NUM_HELPERS;
        g_helper_done.store(0, std::memory_order_seq_cst);
        g_helper_active.store(NUM_HELPERS, std::memory_order_seq_cst);
        g_helper_gen.fetch_add(1, std::memory_order_seq_cst);
        g_helper_gen.notify_all();
        if(!spin_until([]{
             return g_helper_done.load(std::memory_order_seq_cst) == NUM_HELPERS;
           }, PHASE_TIMEOUT)) {
          std::snprintf(g_msg, sizeof(g_msg),
            "round %d: concurrent notifier threads did not finish notify_one() "
            "within the timeout (livelock inside the notifier)", round);
          fail(g_msg);
        }
      } break;
    }

    // ---- (3) deadlock detection: the notified threads must wake up --------
    if(!spin_until([&]{
         return g_woke.load(std::memory_order_seq_cst) >= expected;
       }, PHASE_TIMEOUT)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: LOST WAKEUP - expected %llu wakeup(s) but only %llu thread(s) "
        "returned from commit_wait() before the timeout (still %zu committed "
        "waiters parked)",
        round,
        static_cast<unsigned long long>(expected),
        static_cast<unsigned long long>(g_woke.load(std::memory_order_seq_cst)),
        g_nf->num_waiters());
      fail(g_msg);
    }

    // ---- (4) let everybody re-commit, then check the exact count ----------
    if(!spin_until(all_committed, PHASE_TIMEOUT)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: only %zu/%zu threads returned to the committed waiter state "
        "after the notification (waiter lost from the notifier)",
        round, g_nf->num_waiters(), NUM_WAITERS);
      fail(g_msg);
    }

    const uint64_t observed = g_woke.load(std::memory_order_seq_cst);
    if(observed != expected) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %d: wrong wakeup count - expected exactly %llu but observed %llu",
        round,
        static_cast<unsigned long long>(expected),
        static_cast<unsigned long long>(observed));
      fail(g_msg);
    }
  }

  // ------------------------------ shutdown ---------------------------------
  if(!spin_until(all_committed, PHASE_TIMEOUT)) {
    std::snprintf(g_msg, sizeof(g_msg),
      "shutdown: only %zu/%zu threads are committed waiters", 
      g_nf->num_waiters(), NUM_WAITERS);
    fail(g_msg);
  }

  g_stop_workers.store(true, std::memory_order_release);
  g_nf->notify_all();

  if(!spin_until([]{
       return g_workers_exited.load(std::memory_order_acquire) == NUM_WAITERS;
     }, PHASE_TIMEOUT)) {
    std::snprintf(g_msg, sizeof(g_msg),
      "shutdown: LOST WAKEUP - notify_all() failed to release all waiters "
      "(%zu/%zu threads exited, %zu still parked)",
      g_workers_exited.load(std::memory_order_acquire), NUM_WAITERS,
      g_nf->num_waiters());
    fail(g_msg);
  }

  for(auto& t : workers) {
    t.join();
  }

  g_stop_helpers.store(true, std::memory_order_release);
  g_helper_active.store(0, std::memory_order_release);
  g_helper_gen.fetch_add(1, std::memory_order_seq_cst);
  g_helper_gen.notify_all();

  if(!spin_until([]{
       return g_helpers_exited.load(std::memory_order_acquire) == NUM_HELPERS;
     }, PHASE_TIMEOUT)) {
    fail("shutdown: notifier helper threads failed to exit");
  }

  for(auto& t : helpers) {
    t.join();
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

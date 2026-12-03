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
// Test: the prepare_wait -> commit_wait window of tf::AtomicNotifier
// ---------------------------------------------------------------------------

namespace {

constexpr size_t NW = 4;                 // number of concurrent waiters

std::atomic<const char*>        g_phase{"startup"};
std::atomic<unsigned long long> g_progress{0};
std::atomic<bool>               g_finished{false};
volatile int                    g_sink = 0;

inline void step(const char* p) {
  g_phase.store(p, std::memory_order_relaxed);
  g_progress.fetch_add(1, std::memory_order_relaxed);
}

// Turns a hang (blocked commit_wait / never-returning phase) into a reported
// failure instead of letting the harness kill us.
void watchdog_main() {
  unsigned long long last = g_progress.load(std::memory_order_relaxed);
  int stalled_ms = 0;
  while(!g_finished.load(std::memory_order_relaxed)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    unsigned long long p = g_progress.load(std::memory_order_relaxed);
    if(p == last) {
      stalled_ms += 50;
      if(stalled_ms >= 8000) {
        fail(g_phase.load(std::memory_order_relaxed));
      }
    }
    else {
      last = p;
      stalled_ms = 0;
    }
  }
}

struct Shared {
  tf::AtomicNotifier* nf {nullptr};
  std::atomic<unsigned> round     {0};
  std::atomic<int>      prepared  {0};
  std::atomic<int>      committed {0};
  std::atomic<int>      notified  {0};
  std::atomic<int>      mode      {0};
  std::atomic<int>      spin      {0};
  std::atomic<bool>     stop      {false};
};

Shared sh;

void waiter_main(size_t id) {
  unsigned my = 0;
  for(;;) {
    ++my;
    // wait for this round to be opened by the main thread
    while(sh.round.load(std::memory_order_acquire) < my) {
      if(sh.stop.load(std::memory_order_acquire)) return;
      std::this_thread::yield();
    }
    if(sh.stop.load(std::memory_order_acquire)) return;

    const int mode = sh.mode.load(std::memory_order_relaxed);
    const int spin = sh.spin.load(std::memory_order_relaxed);

    // ---- enter the two-phase protocol -----------------------------------
    sh.nf->prepare_wait(id);
    sh.prepared.fetch_add(1, std::memory_order_release);

    if(mode == 0) {
      // Make the notification land *strictly inside* the window: do not enter
      // commit_wait until the notifying thread has fully finished notifying.
      while(sh.notified.load(std::memory_order_acquire) == 0) {
        std::this_thread::yield();
      }
    }
    else if(mode == 2) {
      // small variable delay: notification races with entering commit_wait
      for(int k = 0; k < spin; ++k) {
        g_sink = g_sink + 1;
      }
    }
    // mode == 1: dive straight into commit_wait (tightest race)

    sh.nf->commit_wait(id);   // must return: a notify happened after prepare_wait
    sh.committed.fetch_add(1, std::memory_order_release);
  }
}

} // namespace

int main() {

  std::thread wd(watchdog_main);

  tf::AtomicNotifier* det = new tf::AtomicNotifier(1);   // single-waiter probe
  sh.nf = new tf::AtomicNotifier(NW);                    // concurrent probe

  std::vector<std::thread> ws;
  ws.reserve(NW);
  for(size_t i = 0; i < NW; ++i) {
    ws.emplace_back(waiter_main, i);
  }

  const auto t0 = std::chrono::steady_clock::now();
  const unsigned MAXR = 2000;
  unsigned r = 0;

  while(r < MAXR &&
        std::chrono::steady_clock::now() - t0 < std::chrono::seconds(10)) {

    ++r;
    std::fprintf(stderr, "ROUND %u\n", r);

    // ------------------------------------------------------------------
    // (1) deterministic single-waiter probe of the window
    // ------------------------------------------------------------------
    step("deterministic probe: prepare_wait() stalled");
    det->prepare_wait(0);
    if(det->num_waiters() != 1) {
      fail("num_waiters() != 1 immediately after prepare_wait() "
           "(waiter not registered in the prepare/commit window)");
    }

    // notification issued strictly between prepare_wait and commit_wait
    if(r & 1u) det->notify_all();
    else       det->notify_one();

    step("deterministic probe: commit_wait() blocked although a notification "
         "was issued between prepare_wait() and commit_wait() (lost wakeup)");
    det->commit_wait(0);

    if(det->num_waiters() != 0) {
      fail("num_waiters() != 0 after commit_wait() returned "
           "(waiter slot never released by commit_wait)");
    }

    // the cancel path must also release the slot
    step("deterministic probe: cancel_wait() stalled");
    det->prepare_wait(0);
    det->cancel_wait(0);
    if(det->num_waiters() != 0) {
      fail("num_waiters() != 0 after prepare_wait()/cancel_wait() pair");
    }

    // ------------------------------------------------------------------
    // (2) concurrent probe: NW threads parked inside the window
    // ------------------------------------------------------------------
    sh.prepared.store(0, std::memory_order_relaxed);
    sh.committed.store(0, std::memory_order_relaxed);
    sh.notified.store(0, std::memory_order_relaxed);
    sh.mode.store(int(r % 3), std::memory_order_relaxed);
    sh.spin.store(int((r * 13) % 200), std::memory_order_relaxed);

    step("concurrent probe: opening round");
    sh.round.store(r, std::memory_order_release);

    step("concurrent probe: waiter threads never returned from prepare_wait()");
    while(sh.prepared.load(std::memory_order_acquire) != int(NW)) {
      std::this_thread::yield();
    }

    if(sh.nf->num_waiters() != NW) {
      fail("num_waiters() does not equal the number of threads that completed "
           "prepare_wait() (waiter accounting broken in the prepare/commit window)");
    }

    // the notification lands inside every thread's prepare/commit window
    step("concurrent probe: notify inside the window");
    if(r % 2 == 0) sh.nf->notify_all();
    else           sh.nf->notify_n(NW);
    sh.notified.store(1, std::memory_order_release);

    step("concurrent probe: commit_wait() never returned although the "
         "notification happened after prepare_wait() (lost wakeup)");
    while(sh.committed.load(std::memory_order_acquire) != int(NW)) {
      std::this_thread::yield();
    }

    if(sh.nf->num_waiters() != 0) {
      fail("num_waiters() != 0 after every waiter returned from commit_wait() "
           "(waiter count not released, notifier state corrupted)");
    }
  }

  // ------------------------------------------------------------------
  // shutdown
  // ------------------------------------------------------------------
  step("shutdown: releasing waiter threads");
  sh.stop.store(true, std::memory_order_release);
  sh.round.store(r + 1000000u, std::memory_order_release);

  step("shutdown: joining waiter threads");
  for(auto& t : ws) {
    t.join();
  }

  if(sh.nf->num_waiters() != 0) {
    fail("notifier still reports pending waiters after all threads finished");
  }
  if(det->num_waiters() != 0) {
    fail("single-waiter notifier still reports pending waiters at the end");
  }

  step("shutdown: destroying notifiers");
  delete sh.nf;   // also exercises the internal invariant assertion
  delete det;

  g_finished.store(true, std::memory_order_relaxed);
  wd.join();

  std::fprintf(stderr, "no bug found after %u rounds\n", r);
  return 0;
}

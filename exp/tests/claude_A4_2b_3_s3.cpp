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
// The test targets the two-phase protocol:
//
//   waiter :  prepare_wait(w)  |  check predicate  |  commit_wait(w)
//   notify :                     predicate = true; notify_*()
//
// A notify() that happens *after* prepare_wait() but *before* commit_wait()
// must still wake the waiter (the epoch bump must be observed by commit_wait).
// If it does not, the waiter blocks forever -> lost wakeup.
//
// All waits are bounded, and the whole program is bounded well below 25s.
// ---------------------------------------------------------------------------

namespace {

using Clock = std::chrono::steady_clock;
Clock::time_point g_start;

bool timeup(int sec) {
  return (Clock::now() - g_start) >= std::chrono::seconds(sec);
}

inline void busy(unsigned k) {
  for(volatile unsigned i = 0; i < k; ++i) { }
}

// Waits until a (monotonically increasing) counter reaches `want`.
// Returns false on timeout instead of hanging.
bool wait_val(std::atomic<int>& a, int want, int ms) {
  auto t0 = Clock::now();
  long spins = 0;
  while(a.load(std::memory_order_acquire) < want) {
    if((++spins & 0x3FF) == 0) {
      if((Clock::now() - t0) >= std::chrono::milliseconds(ms)) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      std::this_thread::yield();
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Phase A: deterministic interleaving. The notifier is *forced* to run its
// "predicate = true; notify()" sequence strictly between the waiter's
// prepare_wait() (and its predicate re-check) and its commit_wait().
// ---------------------------------------------------------------------------
void phase_A(unsigned windowspin, int kind) {

  // leaked on purpose: never run ~AtomicNotifier()
  auto* n = new tf::AtomicNotifier(1);

  std::atomic<int> stage{0};      // 0 -> 1 (waiter in window) -> 2 (notify done)
  std::atomic<int> pred{0};
  std::atomic<int> fin{0};
  std::atomic<int> cancelled{0};
  std::atomic<int> wtimeout{0};
  std::atomic<int> stimeout{0};

  std::thread w([&]{
    n->prepare_wait(0);
    if(pred.load()) {                 // cannot happen with this handshake
      n->cancel_wait(0);
      cancelled.store(1);
      fin.store(1, std::memory_order_release);
      return;
    }
    // ---- we are now inside the targeted window ----
    stage.store(1, std::memory_order_release);
    if(!wait_val(stage, 2, 2000)) {   // let the notifier fire inside the window
      wtimeout.store(1);
    }
    busy(windowspin);
    n->commit_wait(0);                // must return: epoch was bumped
    fin.store(1, std::memory_order_release);
  });

  std::thread s([&]{
    if(!wait_val(stage, 1, 2000)) {
      stimeout.store(1);
      return;
    }
    pred.store(1);                    // predicate first ...
    switch(kind) {                    // ... then notify (inside the window)
      case 0:  n->notify_one(); break;
      case 1:  n->notify_all(); break;
      default: n->notify_n(1);  break;
    }
    stage.store(2, std::memory_order_release);
  });

  if(!wait_val(fin, 1, 5000)) {
    fail("AtomicNotifier: waiter stuck in commit_wait() although the notifier "
         "set the predicate and notified between prepare_wait() and "
         "commit_wait() (lost wakeup in the two-phase window)");
  }
  w.join();
  s.join();

  if(cancelled.load()) {
    return;  // not a bug, just an unexpected (impossible) handshake path
  }
  if(wtimeout.load() && !stimeout.load()) {
    // the notifier's side never completed while the waiter sat in the window
    // (still not fatal by itself; only report if we also lost the wakeup,
    //  which is already handled above)
  }
}

// ---------------------------------------------------------------------------
// Phase B: racy interleaving. The waiter runs the canonical loop with an
// artificially widened prepare_wait/commit_wait window; the notifier fires at
// varying offsets so that it sometimes lands exactly in that window.
// ---------------------------------------------------------------------------
void phase_B(unsigned windowspin, unsigned predelay, int sleep_us) {

  auto* n = new tf::AtomicNotifier(1);   // leaked on purpose

  std::atomic<int> pred{0};
  std::atomic<int> fin{0};
  std::atomic<int> ready{0};

  std::thread w([&]{
    ready.store(1, std::memory_order_release);
    for(int it = 0; it < 100000; ++it) {
      if(pred.load()) {
        break;
      }
      n->prepare_wait(0);
      if(pred.load()) {
        n->cancel_wait(0);
        break;
      }
      busy(windowspin);                  // <-- the targeted window
      n->commit_wait(0);
    }
    fin.store(1, std::memory_order_release);
  });

  wait_val(ready, 1, 2000);
  if(sleep_us > 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
  }
  busy(predelay);

  pred.store(1);
  n->notify_one();

  if(!wait_val(fin, 1, 5000)) {
    fail("AtomicNotifier: waiter never woke up after 'predicate = true; "
         "notify_one()' (notify raced with the prepare_wait/commit_wait "
         "window) -- lost wakeup");
  }
  w.join();
}

// ---------------------------------------------------------------------------
// Phase C: two waiters, both parked inside the window, woken by notify_all().
// ---------------------------------------------------------------------------
void phase_C() {

  auto* n = new tf::AtomicNotifier(2);   // leaked on purpose

  std::atomic<int> inwin{0};
  std::atomic<int> released{0};
  std::atomic<int> pred{0};
  std::atomic<int> done{0};

  auto body = [&](size_t idx) {
    n->prepare_wait(idx);
    if(pred.load()) {                    // legal fast path, no bug
      n->cancel_wait(idx);
      done.fetch_add(1, std::memory_order_release);
      return;
    }
    inwin.fetch_add(1, std::memory_order_release);
    wait_val(released, 1, 2000);         // stay in the window
    n->commit_wait(idx);
    done.fetch_add(1, std::memory_order_release);
  };

  std::thread t0(body, 0);
  std::thread t1(body, 1);

  wait_val(inwin, 2, 2000);              // both inside the window (best effort)
  pred.store(1);
  n->notify_all();                       // notify inside the window
  released.store(1, std::memory_order_release);

  if(!wait_val(done, 2, 5000)) {
    fail("AtomicNotifier: at least one of two waiters stuck in commit_wait() "
         "after notify_all() issued between prepare_wait() and commit_wait()");
  }
  t0.join();
  t1.join();
}

} // namespace

int main() {

  g_start = Clock::now();

  const int MAX_ROUNDS = 4000;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    if(timeup(12)) {
      break;
    }

    // deterministic window, rotating over notify_one/notify_all/notify_n
    if(!timeup(13)) {
      phase_A(static_cast<unsigned>((r % 7) * 40), r % 3);
    }

    // racy window with several different offsets
    for(int k = 0; k < 6 && !timeup(13); ++k) {
      unsigned ws = static_cast<unsigned>((k * 37 + (r % 11) * 5));
      unsigned pd = static_cast<unsigned>(((r + k) % 13) * 25);
      int us      = ((r + k) % 4 == 0) ? ((r + k) % 3) : 0;
      phase_B(ws, pd, us);
    }

    // two waiters + notify_all inside the window
    if(!timeup(13)) {
      phase_C();
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

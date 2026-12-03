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
// Test: the prepare_wait -> commit_wait transition window.
//
// Protocol under test (from the class documentation):
//
//   waiter:                              notifier:
//     if(predicate) act();                 predicate = true;
//     prepare_wait(w);                     notify(...);
//     if(predicate) { cancel_wait(w); }
//     else          { commit_wait(w); }
//
// The dangerous interval is between the waiter's *failed* predicate re-check
// and its call to commit_wait(): the waiter is already counted in _state, but
// is not yet blocked on the futex.  A notify issued in that interval must
// still be observed by commit_wait (through the epoch), otherwise the waiter
// sleeps forever even though the predicate is true.
//
// The test pins waiters inside exactly that interval with a handshake flag,
// then fires the notifier at a randomized offset so that the notify lands
// both before and after the waiter actually reaches _state.wait().
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

inline unsigned xorshift(unsigned& s) {
  s ^= s << 13; s ^= s >> 17; s ^= s << 5;
  return s;
}

// A spin that the optimizer cannot remove.
inline void burn(int n) {
  volatile int sink = 0;
  for(int i = 0; i < n; ++i) {
    sink = sink + 1;
  }
  (void)sink;
}

struct Round {
  std::atomic<int> predicate {0};   // user predicate
  std::atomic<int> in_window {0};   // #waiters sitting between the re-check and commit_wait
  std::atomic<int> woke      {0};   // #waiters that returned from commit_wait/cancel_wait
};

void waiter_body(tf::AtomicNotifier& ec, size_t idx, Round& r, int spin) {

  // fast path check
  if(r.predicate.load(std::memory_order_seq_cst)) {
    r.woke.fetch_add(1, std::memory_order_release);
    return;
  }

  ec.prepare_wait(idx);

  // re-check after registering
  if(r.predicate.load(std::memory_order_seq_cst)) {
    ec.cancel_wait(idx);
    r.woke.fetch_add(1, std::memory_order_release);
    return;
  }

  // ---- we are now inside the targeted window ----
  r.in_window.fetch_add(1, std::memory_order_release);

  // let the notifier interleave here; the delay decides whether the notify
  // arrives before or after we are actually parked inside commit_wait().
  burn(spin);

  ec.commit_wait(idx);
  // -----------------------------------------------

  r.woke.fetch_add(1, std::memory_order_release);
}

bool wait_for(std::atomic<int>& v, int target, std::chrono::milliseconds limit) {
  const auto dl = clk::now() + limit;
  while(v.load(std::memory_order_acquire) < target) {
    if(clk::now() > dl) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

} // namespace

int main() {

  // heap-allocated on purpose: on a detected failure we exit(1) while a waiter
  // may still be blocked, and we must not trip the destructor's assertion.
  auto* ec = new tf::AtomicNotifier(4);

  const auto deadline   = clk::now() + std::chrono::seconds(18);
  const int  MAX_ROUNDS = 3000;

  unsigned rng = 0x9e3779b9u;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    if(clk::now() >= deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    const int nw    = (round % 3 == 0) ? 2 : 1;          // 1 or 2 waiters
    const int spinW = static_cast<int>(xorshift(rng) % 600);
    const int spinN = static_cast<int>(xorshift(rng) % 600);

    Round r;

    std::vector<std::thread> ts;
    ts.reserve(static_cast<size_t>(nw));
    for(int i = 0; i < nw; ++i) {
      ts.emplace_back(waiter_body, std::ref(*ec), static_cast<size_t>(i),
                      std::ref(r), spinW + 11 * i);
    }

    // Every waiter has done prepare_wait() and has already seen predicate==0,
    // i.e. all of them sit inside the prepare_wait -> commit_wait window.
    if(!wait_for(r.in_window, nw, std::chrono::milliseconds(5000))) {
      fail("waiter never reached the prepare_wait/commit_wait window");
    }

    // Slide the notify to a random position inside the window.
    burn(spinN);

    // notifier side of the protocol: publish predicate, then notify.
    r.predicate.store(1, std::memory_order_seq_cst);

    if(nw == 1) {
      switch(round % 3) {
        case 0:  ec->notify_all();  break;
        case 1:  ec->notify_one();  break;
        default: ec->notify_n(1);   break;
      }
    }
    else {
      // more than one waiter must be released -> broadcast
      if(round % 2) {
        ec->notify_all();
      }
      else {
        ec->notify_n(static_cast<size_t>(nw));
      }
    }

    // Every waiter must come back out; the notify was issued strictly after
    // each waiter registered itself, so none of them may stay asleep.
    if(!wait_for(r.woke, nw, std::chrono::milliseconds(2000))) {
      fail("lost wakeup: commit_wait() never returned although the notify was "
           "issued after prepare_wait() and after the predicate was set "
           "(notify interleaved in the prepare_wait/commit_wait window)");
    }

    for(auto& t : ts) {
      t.join();
    }

    // every prepare_wait must have been matched by a commit_wait/cancel_wait
    if(ec->num_waiters() != 0) {
      fail("waiter count not restored to 0 after all waiters returned");
    }
  }

  // final sanity: notifying with no waiters must be a no-op and must not
  // corrupt the waiter count.
  ec->notify_one();
  ec->notify_all();
  ec->notify_n(ec->size());
  if(ec->num_waiters() != 0) {
    fail("notify with no waiters corrupted the waiter count");
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

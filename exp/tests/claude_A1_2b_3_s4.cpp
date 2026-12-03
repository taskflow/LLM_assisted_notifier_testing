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
// Test: interleave a notification into the prepare_wait / commit_wait window.
//
// Waiter thread (canonical usage from the class documentation):
//     if (predicate) act();
//     ec.prepare_wait(i);
//     if (predicate) { ec.cancel_wait(i); act(); }
//     else           { ec.commit_wait(i); }
//
// Notifier thread:
//     predicate = true;
//     ec.notify_*();
//
// Both threads meet at a spin barrier each round and then execute their
// critical section after a per-round jitter, so the notification slides across
// the whole prepare_wait -> commit_wait window over many rounds.
//
// The predicate itself is accessed with relaxed atomics (as taskflow's executor
// does): the store/load ordering that makes the protocol deadlock-free must be
// provided by the notifier's own seq_cst fences.  If that ordering is broken,
// the notifier misses the waiter count while the waiter misses the predicate,
// and the waiter parks forever in commit_wait -> detected below.
// ---------------------------------------------------------------------------

namespace {

using clock_type = std::chrono::steady_clock;

inline void relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#else
  __asm__ __volatile__("" ::: "memory");
#endif
}

inline void spin(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    relax();
  }
}

std::atomic<uint64_t> g_round        {0};   // published round id
std::atomic<int>      g_stop         {0};
std::atomic<int>      g_arrived      {0};   // per-round rendezvous
std::atomic<int>      g_pred         {0};   // the user predicate
std::atomic<int>      g_waiter_done  {0};
std::atomic<int>      g_notif_done   {0};
std::atomic<int>      g_entered_wait {0};   // waiter reached commit_wait
std::atomic<unsigned> g_spin_w       {0};
std::atomic<unsigned> g_spin_n       {0};
std::atomic<int>      g_mode         {0};

bool round_wait(uint64_t next) {
  while(g_round.load(std::memory_order_acquire) < next) {
    if(g_stop.load(std::memory_order_acquire)) return false;
    relax();
  }
  return g_stop.load(std::memory_order_acquire) == 0;
}

bool barrier_wait() {
  g_arrived.fetch_add(1, std::memory_order_acq_rel);
  while(g_arrived.load(std::memory_order_acquire) < 2) {
    if(g_stop.load(std::memory_order_acquire)) return false;
    relax();
  }
  return true;
}

void waiter_fn(tf::AtomicNotifier* ec) {
  for(uint64_t next = 1; ; ++next) {
    if(!round_wait(next))  return;
    if(!barrier_wait())    return;

    spin(g_spin_w.load(std::memory_order_relaxed));

    if(g_pred.load(std::memory_order_relaxed) == 0) {
      ec->prepare_wait(0);
      // ---- window opens here: a notify() may arrive at any moment ----
      if(g_pred.load(std::memory_order_relaxed) != 0) {
        ec->cancel_wait(0);
      }
      else {
        g_entered_wait.store(1, std::memory_order_relaxed);
        ec->commit_wait(0);
      }
      // ---- window closes ----
    }

    g_waiter_done.store(1, std::memory_order_release);
  }
}

void notifier_fn(tf::AtomicNotifier* ec) {
  for(uint64_t next = 1; ; ++next) {
    if(!round_wait(next))  return;
    if(!barrier_wait())    return;

    spin(g_spin_n.load(std::memory_order_relaxed));

    g_pred.store(1, std::memory_order_relaxed);   // predicate = true
    switch(g_mode.load(std::memory_order_relaxed)) {
      case 0:  ec->notify_one();  break;
      case 1:  ec->notify_all();  break;
      default: ec->notify_n(1);   break;
    }

    g_notif_done.store(1, std::memory_order_release);
  }
}

} // namespace

int main() {

  constexpr uint64_t MAX_ROUNDS   = 50000;
  constexpr auto     TIME_BUDGET  = std::chrono::seconds(14);
  constexpr auto     ROUND_LIMIT  = std::chrono::seconds(3);

  tf::AtomicNotifier ec(1);

  if(ec.size() != 1) {
    fail("AtomicNotifier::size() does not match the constructed waiter count");
  }

  std::thread tw(waiter_fn,   &ec);
  std::thread tn(notifier_fn, &ec);

  const auto t0 = clock_type::now();
  uint64_t r = 0;

  for(r = 1; r <= MAX_ROUNDS; ++r) {

    if(clock_type::now() - t0 > TIME_BUDGET) {
      break;
    }

    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)r);

    if(ec.num_waiters() != 0) {
      fail("waiter count is non-zero at the beginning of a round "
           "(prepare_wait/cancel_wait/commit_wait accounting is broken)");
    }

    // ---- arm the round -----------------------------------------------------
    unsigned k = (unsigned)r;
    g_pred.store(0, std::memory_order_relaxed);
    g_waiter_done.store(0, std::memory_order_relaxed);
    g_notif_done.store(0, std::memory_order_relaxed);
    g_entered_wait.store(0, std::memory_order_relaxed);
    g_arrived.store(0, std::memory_order_relaxed);
    g_spin_n.store(k % 128, std::memory_order_relaxed);          // slide the
    g_spin_w.store((k / 128) % 17, std::memory_order_relaxed);   // interleaving
    g_mode.store((int)(k % 3), std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    g_round.store(r, std::memory_order_release);

    // ---- wait for both sides to finish this round --------------------------
    const auto deadline = clock_type::now() + ROUND_LIMIT;
    unsigned spins = 0;
    for(;;) {
      const bool wd = g_waiter_done.load(std::memory_order_acquire) != 0;
      const bool nd = g_notif_done.load(std::memory_order_acquire) != 0;
      if(wd && nd) {
        break;
      }
      if(++spins > 20000u) {
        spins = 0;
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        if(clock_type::now() > deadline) {
          if(!nd) {
            fail("notifier thread did not return from notify_*() within 3s "
                 "(notify blocked/looped forever)");
          }
          // The predicate was set and notify_*() already returned, yet the
          // waiter is still inside the prepare_wait/commit_wait window.
          // Prove it is really parked by rescuing it.
          for(int i = 0; i < 100 &&
                         g_waiter_done.load(std::memory_order_acquire) == 0; ++i) {
            ec.notify_all();
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
          }
          if(g_waiter_done.load(std::memory_order_acquire) != 0) {
            if(g_entered_wait.load(std::memory_order_relaxed)) {
              fail("lost wakeup: waiter stayed blocked in commit_wait even though "
                   "the predicate was set and notify_*() ran during the "
                   "prepare_wait/commit_wait window (an extra notify_all() "
                   "released it)");
            }
            fail("lost wakeup inside the prepare_wait/commit_wait window "
                 "(an extra notify_all() was required to release the waiter)");
          }
          fail("waiter never left the prepare_wait/commit_wait window, not even "
               "after repeated rescue notify_all() calls");
        }
      }
      else {
        relax();
      }
    }

    // ---- post-conditions ---------------------------------------------------
    if(ec.num_waiters() != 0) {
      fail("waiter count is non-zero after the round completed "
           "(commit_wait/cancel_wait did not release the registration)");
    }
    if(g_pred.load(std::memory_order_relaxed) != 1) {
      fail("predicate was not observed as set after the notifying thread ran");
    }
  }

  // ---- shutdown ------------------------------------------------------------
  g_stop.store(1, std::memory_order_release);
  g_round.fetch_add(1, std::memory_order_acq_rel);
  ec.notify_all();
  tw.join();
  tn.join();

  if(ec.num_waiters() != 0) {
    fail("waiter count is non-zero at teardown");
  }

  std::fprintf(stderr, "no bug found after %llu rounds\n",
               (unsigned long long)(r - 1));
  return 0;
}

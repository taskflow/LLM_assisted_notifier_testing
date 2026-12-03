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
// Test: interleave a notification into the prepare_wait -> commit_wait window
// ---------------------------------------------------------------------------

namespace {

inline void cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

struct alignas(128) Slot {
  std::atomic<uint64_t> v{0};
  char pad[128 - sizeof(std::atomic<uint64_t>)];
};

Slot g_start;      // iteration index released by the main thread
Slot g_pred;       // the user predicate guarded by the notifier
Slot g_prepared;   // waiter: "I am inside the prepare_wait/commit_wait window"
Slot g_wdone;      // waiter: iteration finished
Slot g_ndone;      // notifier: iteration finished

std::atomic<bool>   g_abort{false};
tf::AtomicNotifier* g_nf = nullptr;

constexpr size_t   NOTIFIER_SIZE = 4;   // only index 0 is used
constexpr uint64_t ITERS_PER_ROUND = 20000;

// wait until the main thread releases iteration `it`
inline bool wait_start(uint64_t it) {
  unsigned spins = 0;
  while(g_start.v.load(std::memory_order_acquire) < it) {
    if(g_abort.load(std::memory_order_relaxed)) return false;
    if(++spins > 512) { spins = 0; std::this_thread::yield(); }
    else              { cpu_pause(); }
  }
  return true;
}

// deterministic mode selection shared by both threads
inline bool handshake_mode(uint64_t it) { return (it & 15) == 0; }

void waiter_fn(uint64_t K) {
  for(uint64_t it = 1; it <= K; ++it) {
    if(!wait_start(it)) return;

    if(handshake_mode(it)) {
      // Deterministically sit in the prepare_wait -> commit_wait window and
      // let the notifier fire there. The release store cannot float above
      // prepare_wait, so the notifier is guaranteed to observe our count.
      g_nf->prepare_wait(0);
      g_prepared.v.store(it, std::memory_order_release);
      g_nf->commit_wait(0);
    }
    else {
      // Documented two-phase usage, racing against the notifier.
      if(g_pred.v.load(std::memory_order_relaxed) == 0) {
        g_nf->prepare_wait(0);
        if(g_pred.v.load(std::memory_order_relaxed) != 0) {
          g_nf->cancel_wait(0);
        }
        else {
          g_nf->commit_wait(0);
        }
      }
    }

    g_wdone.v.store(it, std::memory_order_release);
  }
}

void notifier_fn(uint64_t K) {
  for(uint64_t it = 1; it <= K; ++it) {
    if(!wait_start(it)) return;

    if(handshake_mode(it)) {
      unsigned spins = 0;
      while(g_prepared.v.load(std::memory_order_acquire) < it) {
        if(g_abort.load(std::memory_order_relaxed)) return;
        if(++spins > 512) { spins = 0; std::this_thread::yield(); }
        else              { cpu_pause(); }
      }
      // predicate published with a relaxed store: the ordering with respect to
      // the internal state must be provided by the notifier itself.
      g_pred.v.store(1, std::memory_order_relaxed);
      switch((it >> 4) % 3) {
        case 0:  g_nf->notify_one();          break;
        case 1:  g_nf->notify_all();          break;
        default: g_nf->notify_n(1);           break;
      }
    }
    else {
      unsigned d = static_cast<unsigned>(it % 5);   // jitter into the window
      for(unsigned i = 0; i < d; ++i) cpu_pause();
      g_pred.v.store(1, std::memory_order_relaxed);
      g_nf->notify_one();
    }

    g_ndone.v.store(it, std::memory_order_release);
  }
}

} // namespace

int main() {
  using clock = std::chrono::steady_clock;

  const auto t_begin       = clock::now();
  const auto t_new_round   = t_begin + std::chrono::seconds(12); // start rounds until
  const auto t_hard_stop   = t_begin + std::chrono::seconds(16); // stop iterating
  const auto per_iter_wait = std::chrono::seconds(4);            // watchdog

  // intentionally leaked: std::exit() from fail() must not run its destructor
  g_nf = new tf::AtomicNotifier(NOTIFIER_SIZE);

  bool stop_all = false;

  for(int round = 1; round <= 100000 && !stop_all; ++round) {

    if(clock::now() >= t_new_round) break;

    std::fprintf(stderr, "ROUND %d\n", round);

    g_start.v.store(0, std::memory_order_relaxed);
    g_pred.v.store(0, std::memory_order_relaxed);
    g_prepared.v.store(0, std::memory_order_relaxed);
    g_wdone.v.store(0, std::memory_order_relaxed);
    g_ndone.v.store(0, std::memory_order_relaxed);
    g_abort.store(false, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    std::thread tw(waiter_fn, ITERS_PER_ROUND);
    std::thread tn(notifier_fn, ITERS_PER_ROUND);

    for(uint64_t it = 1; it <= ITERS_PER_ROUND; ++it) {

      g_pred.v.store(0, std::memory_order_release);
      g_start.v.store(it, std::memory_order_release);

      const auto it_deadline = clock::now() + per_iter_wait;
      unsigned spins = 0;

      for(;;) {
        const bool w = g_wdone.v.load(std::memory_order_acquire) >= it;
        const bool n = g_ndone.v.load(std::memory_order_acquire) >= it;
        if(w && n) break;

        if(++spins > 1024) {
          spins = 0;
          if(clock::now() > it_deadline) {
            if(n) {
              fail("waiter never returned from commit_wait even though the "
                   "notifier set the predicate and notified inside the "
                   "prepare_wait/commit_wait window (lost wakeup)");
            }
            else {
              fail("notifier never completed its notify call (stuck notifier)");
            }
          }
          std::this_thread::yield();
        }
        else {
          cpu_pause();
        }
      }

      if(g_nf->num_waiters() != 0) {
        fail("waiter count is non-zero after the two-phase wait completed "
             "(prepare_wait / cancel_wait / commit_wait accounting is broken)");
      }

      if((it & 255) == 0 && clock::now() > t_hard_stop) {
        stop_all = true;
        break;
      }
    }

    g_abort.store(true, std::memory_order_release);
    tw.join();
    tn.join();

    if(g_nf->num_waiters() != 0) {
      fail("waiter count is non-zero at the end of a round");
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

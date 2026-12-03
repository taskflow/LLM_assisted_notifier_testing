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
// This test hammers the window between prepare_wait() and commit_wait().
//
// Protocol under test (from the class documentation):
//
//   waiter:                          notifier:
//     if(predicate) act();             predicate = true;
//     prepare_wait(w);                 notify(...);
//     if(predicate) { cancel_wait(w); act(); }
//     commit_wait(w);
//
// The notifying thread is deliberately released *inside* that window, i.e.
// after the waiter has already registered itself with prepare_wait() but
// before it has entered commit_wait().  A correct implementation must never
// lose the wakeup here: prepare_wait() latches the current epoch, notify()
// bumps the epoch, and commit_wait() must then return immediately instead of
// blocking forever.
//
// Two interleavings are exercised:
//   variant A: the notifier is released right after prepare_wait()  (so the
//              second predicate check races with the notification), and
//   variant B: the notifier is released after the second predicate check has
//              already failed, so the waiter is irrevocably committed to
//              blocking -- the pure "lost wakeup" window.
//
// We also verify the waiter-count bookkeeping (num_waiters() must return to 0
// after every round) and that a returning commit_wait() really corresponds to
// a notification that followed the predicate store.
// ---------------------------------------------------------------------------

namespace {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline void spin(int n) {
  for(int i = 0; i < n; ++i) cpu_relax();
}

using clk = std::chrono::steady_clock;

} // namespace

int main() {

  constexpr int  MAX_ROUNDS       = 3000;
  constexpr auto GLOBAL_BUDGET    = std::chrono::seconds(15);
  constexpr auto ROUND_TIMEOUT    = std::chrono::milliseconds(3000);
  constexpr auto NOTIFIER_TIMEOUT = std::chrono::milliseconds(1000);
  constexpr auto PRED_TIMEOUT     = std::chrono::milliseconds(500);

  const auto t_start         = clk::now();
  const auto global_deadline = t_start + GLOBAL_BUDGET;

  tf::AtomicNotifier ec(4);

  for(int r = 0; r < MAX_ROUNDS; ++r) {

    if(clk::now() >= global_deadline) break;

    std::fprintf(stderr, "ROUND %d\n", r);

    if(ec.num_waiters() != 0) {
      fail("num_waiters() != 0 at the beginning of a round (stale waiter count)");
    }

    const int  W        = (r % 3 == 0) ? 2 : 1;   // number of waiter threads
    const bool variantA = ((r % 2) == 0);         // where the notifier is released
    const int  jitterW  = r % 37;                 // waiter-side delay in the window
    const int  jitterN  = (r / 2) % 23;           // notifier-side delay

    std::atomic<int> predicate{0};   // the user-managed predicate
    std::atomic<int> ready{0};       // waiters that reached the release point
    std::atomic<int> done{0};        // waiters that finished the protocol

    std::vector<std::thread> ths;
    ths.reserve(static_cast<size_t>(W) + 1);

    // ---------------- waiter threads ----------------
    for(int i = 0; i < W; ++i) {
      ths.emplace_back([&, i]{

        const size_t w = static_cast<size_t>(i);

        // fast path
        if(predicate.load(std::memory_order_seq_cst) != 0) {
          done.fetch_add(1, std::memory_order_release);
          return;
        }

        ec.prepare_wait(w);

        if(variantA) {
          // release the notifier *inside* the window, racing with the
          // second predicate check below
          ready.fetch_add(1, std::memory_order_release);
          spin(jitterW);
          if((i & 1) == 0) std::this_thread::yield();
        }

        if(predicate.load(std::memory_order_seq_cst) != 0) {
          ec.cancel_wait(w);
          done.fetch_add(1, std::memory_order_release);
          return;
        }

        if(!variantA) {
          // release the notifier after we already decided to block:
          // the notification lands strictly between prepare_wait() and
          // commit_wait()
          ready.fetch_add(1, std::memory_order_release);
          spin(jitterW);
          if((i & 1) == 0) std::this_thread::yield();
        }

        ec.commit_wait(w);

        // commit_wait() returned, so an epoch change (a notification) was
        // observed.  The only notification of this round is issued *after*
        // the predicate store, hence the predicate must become visible.
        if(predicate.load(std::memory_order_seq_cst) == 0) {
          const auto dl = clk::now() + PRED_TIMEOUT;
          while(predicate.load(std::memory_order_seq_cst) == 0 && clk::now() < dl) {
            std::this_thread::yield();
          }
          if(predicate.load(std::memory_order_seq_cst) == 0) {
            fail("commit_wait returned without any matching notification "
                 "(predicate never set)");
          }
        }

        done.fetch_add(1, std::memory_order_release);
      });
    }

    // ---------------- notifier thread ----------------
    ths.emplace_back([&]{
      const auto dl = clk::now() + NOTIFIER_TIMEOUT;
      while(ready.load(std::memory_order_acquire) < W && clk::now() < dl) {
        cpu_relax();
      }
      spin(jitterN);

      predicate.store(1, std::memory_order_seq_cst);

      if(W > 1) {
        ec.notify_all();
      }
      else {
        ec.notify_one();
      }
    });

    // ---------------- watchdog ----------------
    const auto round_deadline = clk::now() + ROUND_TIMEOUT;
    while(done.load(std::memory_order_acquire) < W && clk::now() < round_deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    if(done.load(std::memory_order_acquire) < W) {
      for(auto& t : ths) t.detach();
      fail("lost wakeup: a waiter is stuck in commit_wait although notify() "
           "was issued between prepare_wait and commit_wait");
    }

    for(auto& t : ths) t.join();

    if(ec.num_waiters() != 0) {
      fail("waiter count not restored to 0 after all waiters completed "
           "(prepare/cancel/commit bookkeeping is broken)");
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

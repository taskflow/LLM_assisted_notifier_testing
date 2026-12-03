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

static volatile unsigned g_sink = 0u;

// cheap, non-yielding delay used to slide the notification around inside the
// prepare_wait -> commit_wait window
static inline void tiny_spin(unsigned n) {
  unsigned s = g_sink;
  for(unsigned i = 0; i < n; ++i) {
    s = s * 1664525u + 1013904223u;
  }
  g_sink = s;
}

int main() {

  using clock = std::chrono::steady_clock;

  const auto t_start    = clock::now();
  const auto time_limit = std::chrono::seconds(15);
  const int  MAX_ROUNDS = 2000;

  unsigned rng = 0x1234567u;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    if(clock::now() - t_start > time_limit) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    const int K = 1 + (round % 3);                 // 1..3 concurrent waiters
    tf::AtomicNotifier ec(static_cast<size_t>(K));

    std::atomic<int> pred {0};                     // user predicate
    std::atomic<int> ready{0};                     // waiters inside the window
    std::atomic<int> woke {0};                     // waiters that finished
    std::atomic<int> hs_ok{1};                     // handshake completed in time

    std::vector<std::thread> ws;
    ws.reserve(static_cast<size_t>(K));

    for(int i = 0; i < K; ++i) {

      rng = rng * 1664525u + 1013904223u;
      const unsigned d = (rng >> 13) % 300u;

      ws.emplace_back([&, i, d] {

        // canonical waiting protocol -------------------------------------
        if(pred.load(std::memory_order_seq_cst)) {
          woke.fetch_add(1, std::memory_order_seq_cst);
          return;                                  // fast path
        }

        ec.prepare_wait(static_cast<size_t>(i));

        if(pred.load(std::memory_order_seq_cst)) {
          ec.cancel_wait(static_cast<size_t>(i));  // cancel path
          woke.fetch_add(1, std::memory_order_seq_cst);
          return;
        }

        // ---- we are now strictly between prepare_wait and commit_wait ----
        ready.fetch_add(1, std::memory_order_seq_cst);

        tiny_spin(d);                              // widen/slide the window

        ec.commit_wait(static_cast<size_t>(i));

        // commit_wait may only return once the epoch moved, which in this
        // test can only be caused by a notify that follows pred.store(1).
        auto lim = clock::now() + std::chrono::milliseconds(500);
        while(!pred.load(std::memory_order_seq_cst)) {
          if(clock::now() > lim) {
            fail("commit_wait returned although no notification had been "
                 "issued for this waiter (predicate never became true)");
          }
          std::this_thread::yield();
        }

        woke.fetch_add(1, std::memory_order_seq_cst);
      });
    }

    rng = rng * 1664525u + 1013904223u;
    const unsigned nd   = (rng >> 11) % 300u;
    const int      mode = round % 3;

    // notifying thread: fires *inside* the prepare_wait/commit_wait window
    std::thread nt([&] {

      auto lim = clock::now() + std::chrono::seconds(3);
      while(ready.load(std::memory_order_seq_cst) < K) {
        if(clock::now() > lim) {                   // pathological scheduling
          hs_ok.store(0, std::memory_order_seq_cst);
          break;
        }
        std::this_thread::yield();
      }

      // every waiter has registered and already missed the predicate
      pred.store(1, std::memory_order_seq_cst);

      if(mode == 0) {
        // fire immediately: tightest race against the entry of commit_wait
      }
      else if(mode == 1) {
        tiny_spin(nd);                             // somewhere in the middle
      }
      else {
        // let the waiters get deep inside the blocking wait
        std::this_thread::sleep_for(std::chrono::microseconds(300));
      }

      if(K == 1)            ec.notify_one();
      else if(mode == 1)    ec.notify_n(static_cast<size_t>(K));
      else                  ec.notify_all();
    });

    // ---- watchdog: a correct notifier wakes everybody promptly ----------
    bool stuck = false;
    auto dl = clock::now() + std::chrono::milliseconds(2000);
    while(woke.load(std::memory_order_seq_cst) < K) {
      if(clock::now() > dl) { stuck = true; break; }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }

    if(stuck) {
      // try to rescue the blocked waiters so we can report instead of hang
      auto rdl = clock::now() + std::chrono::seconds(3);
      while(woke.load(std::memory_order_seq_cst) < K && clock::now() < rdl) {
        ec.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      const bool rescued = (woke.load(std::memory_order_seq_cst) >= K);

      if(!rescued) {
        fail("waiter never returned from commit_wait, even after repeated "
             "notify_all (lost wakeup in the prepare_wait/commit_wait window)");
      }
      if(hs_ok.load(std::memory_order_seq_cst) != 0) {
        fail("waiter stayed blocked in commit_wait after a notification was "
             "issued inside the prepare_wait/commit_wait window; only extra "
             "notifications released it (missed wakeup)");
      }
      // handshake itself timed out (extreme load): not a notifier bug
    }

    for(auto& t : ws) t.join();
    nt.join();

    if(ec.num_waiters() != 0) {
      fail("waiter count was not restored to zero after all waiters left "
           "(prepare_wait/cancel_wait/commit_wait bookkeeping mismatch)");
    }
    if(ec.size() != static_cast<size_t>(K)) {
      fail("notifier size changed unexpectedly");
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

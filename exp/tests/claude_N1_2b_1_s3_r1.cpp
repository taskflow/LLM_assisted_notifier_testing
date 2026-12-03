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
// Lost-wakeup test driving the *documented* two-phase protocol with a real
// user predicate:
//
//   waiter:                               notifier:
//     if(predicate) consume                 predicate = true
//     prepare_wait(wid)                     notify_*()
//     if(predicate) { cancel_wait; ... }
//     commit_wait(wid)        // park
//
// The correctness of this handshake relies on a sequentially-consistent fence
// between the pre-wait registration inside prepare_wait() and the subsequent
// predicate re-check (the notifier side has its own seq_cst fence at the top
// of notify_*).  If that fence is missing/weakened, the waiter may read a
// stale predicate while the notifier reads a stale state -> the waiter parks
// forever even though work is pending.
//
// Hence:
//   * the predicate re-check is placed *immediately* after prepare_wait() with
//     relaxed ordering and no intervening barrier of our own,
//   * the producer publishes the predicate and notifies back-to-back,
//   * the publication instant is jittered so that it keeps landing inside the
//     prepare_wait()/re-check window of some worker,
//   * no thread is ever forced into the "fully committed" state first.
//
// A lost wakeup shows up as all workers parked with tokens outstanding; it is
// detected with a generous timeout (a correct implementation can never stall
// for seconds here) and confirmed by seeing an extra notify_all() unstick it.
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static volatile unsigned g_sink = 0;

static inline void tiny_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    g_sink = g_sink + 1u;
  }
}

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  const unsigned N = (hw < 4u) ? 4u : (hw > 8u ? 8u : hw);   // worker threads

  const auto START            = clk::now();
  const auto PRODUCE_DEADLINE = START + std::chrono::seconds(14);
  const auto STALL_TIMEOUT    = std::chrono::milliseconds(3000);
  const auto RECOVER_TIMEOUT  = std::chrono::milliseconds(2000);
  const unsigned CYCLES_PER_ROUND = 400;

  std::fprintf(stderr, "lost-wakeup test: %u workers + 1 producer\n", N);

  // heap allocated and intentionally leaked: a fail()/exit() while threads are
  // parked must not trip the notifier's destructor assertion
  tf::NonblockingNotifier* nf = new tf::NonblockingNotifier(N);

  std::atomic<int>                tokens  {0};   // the user predicate
  std::atomic<unsigned long long> consumed{0};
  std::atomic<bool>               stop    {false};
  std::atomic<unsigned>           exited  {0};

  std::vector<std::thread> workers;
  workers.reserve(N);

  for(unsigned i = 0; i < N; ++i) {
    workers.emplace_back([&, i]{
      for(;;) {
        // ---- fast path: try to grab work --------------------------------
        bool got = false;
        int t = tokens.load(std::memory_order_relaxed);
        while(t > 0) {
          if(tokens.compare_exchange_weak(t, t - 1,
                                          std::memory_order_relaxed,
                                          std::memory_order_relaxed)) {
            got = true;
            break;
          }
        }
        if(got) {
          consumed.fetch_add(1, std::memory_order_release);
          continue;
        }

        if(stop.load(std::memory_order_relaxed)) {
          break;
        }

        // ---- two-phase wait ---------------------------------------------
        nf->prepare_wait(i);

        // The predicate re-check sits directly after prepare_wait(), with
        // relaxed ordering and no barrier of our own in between: this is
        // exactly what the fence inside prepare_wait() has to protect.
        if(tokens.load(std::memory_order_relaxed) > 0 ||
           stop.load(std::memory_order_relaxed)) {
          nf->cancel_wait(i);
          continue;
        }

        nf->commit_wait(i);     // park
      }
      exited.fetch_add(1, std::memory_order_release);
    });
  }

  uint64_t rng   = 0x243F6A8885A308D3ull;
  unsigned round = 0;

  while(clk::now() < PRODUCE_DEADLINE) {

    ++round;
    std::fprintf(stderr, "ROUND %u\n", round);

    for(unsigned c = 0; c < CYCLES_PER_ROUND; ++c) {

      rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;

      const unsigned mode = static_cast<unsigned>(rng & 15u);
      unsigned k = 1;
      if(mode == 1)       k = (N >= 2 ? 2u : 1u);
      else if(mode == 2)  k = (N / 2 ? N / 2 : 1u);
      else if(mode == 3)  k = N;

      const unsigned long long before = consumed.load(std::memory_order_acquire);

      // Occasionally let everybody settle into the committed-waiter state,
      // so both "notify a pre-waiter" and "notify a parked waiter" are hit.
      if(mode == 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(150));
      }

      // Sub-microsecond jitter: slides the publication instant across the
      // prepare_wait() -> predicate-recheck window of the workers that are
      // on their way back to sleep.
      tiny_delay(static_cast<unsigned>((rng >> 20) & 255u));

      // publish the predicate, then notify -- back to back
      tokens.store(static_cast<int>(k), std::memory_order_relaxed);

      if(k == 1) {
        nf->notify_one();
      }
      else if(k >= N) {
        if((rng >> 9) & 1u) nf->notify_all();
        else                nf->notify_n(k);
      }
      else {
        if((rng >> 9) & 1u) {
          nf->notify_n(k);
        }
        else {
          for(unsigned j = 0; j < k; ++j) nf->notify_one();
        }
      }

      // ---- wait for the work to be consumed -----------------------------
      auto t0 = clk::now();
      unsigned spins = 0;
      while(consumed.load(std::memory_order_acquire) - before < k) {
        if(++spins >= 400u) {
          spins = 0;
          if(clk::now() - t0 > STALL_TIMEOUT) {
            std::fprintf(stderr,
              "  stalled: pending tokens=%d, consumed=%llu of %u, "
              "committed waiters=%zu of %u\n",
              tokens.load(std::memory_order_relaxed),
              consumed.load(std::memory_order_acquire) - before, k,
              nf->num_waiters(), N);
            // Confirm that the work really was reachable and that the workers
            // were merely never woken.
            nf->notify_all();
            auto t1 = clk::now();
            while(consumed.load(std::memory_order_acquire) - before < k) {
              if(clk::now() - t1 > RECOVER_TIMEOUT) {
                fail("deadlock: workers never consumed pending work, even "
                     "after an extra notify_all()");
              }
              std::this_thread::yield();
            }
            fail("lost wakeup: all workers stayed parked while the predicate "
                 "was true; an extra notify_all() was needed to release them");
          }
          std::this_thread::yield();
        }
      }

      if(tokens.load(std::memory_order_relaxed) != 0) {
        fail("tokens left behind although every published item was consumed");
      }
      if(consumed.load(std::memory_order_acquire) - before != k) {
        fail("more items consumed than were published (counter corruption)");
      }
    }
  }

  // ---- shutdown ---------------------------------------------------------
  stop.store(true, std::memory_order_release);
  auto ts = clk::now();
  while(exited.load(std::memory_order_acquire) < N) {
    nf->notify_all();
    if(clk::now() - ts > std::chrono::seconds(3)) {
      std::fprintf(stderr, "  %u of %u workers exited, committed waiters=%zu\n",
                   exited.load(std::memory_order_acquire), N, nf->num_waiters());
      fail("lost wakeup at shutdown: repeated notify_all() failed to release "
           "all parked waiters");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }

  for(auto& t : workers) {
    t.join();
  }

  if(nf->num_waiters() != 0) {
    fail("committed waiters remain after every worker exited");
  }

  std::fprintf(stderr, "completed %u rounds (%llu items) with no lost wakeup\n",
               round, consumed.load(std::memory_order_relaxed));

  // notifier intentionally leaked (see above)
  return 0;
}

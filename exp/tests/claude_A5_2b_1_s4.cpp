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
// helpers
// ---------------------------------------------------------------------------

using clk = std::chrono::steady_clock;

static constexpr int NW = 4;          // number of waiter threads / waiter slots
static clk::time_point g_deadline;    // global wall-clock budget

static inline bool over(clk::time_point t0, double seconds) {
  return std::chrono::duration<double>(clk::now() - t0).count() > seconds;
}

// ---------------------------------------------------------------------------
// PHASE A
//
// Requirement (1): every thread is forced into the *committed* waiter state
// (prepare_wait + commit_wait, no predicate short-cut) before any notification
// is issued.  We confirm this through num_waiters() == NW and a settling delay.
//
// Requirement (2): every blocking step is bounded by a timeout, so a lost
// wakeup shows up as a reported failure instead of a hang.
//
// Requirement (3): exactly NW threads must wake per notification -- not fewer
// (lost wakeup) and not a single one before the notification was published
// (a commit_wait that returns without an epoch change).
// ---------------------------------------------------------------------------
static void phase_a() {

  constexpr int K = 10;               // notification cycles in this phase

  tf::AtomicNotifier nf(NW);

  std::atomic<int> go{0};             // release threads into cycle k
  std::atomic<int> woke{0};           // cumulative number of wakeups

  std::vector<std::thread> ts;
  ts.reserve(NW);

  for(int id = 0; id < NW; ++id) {
    ts.emplace_back([&, id] {
      for(int k = 1; k <= K; ++k) {
        while(go.load(std::memory_order_acquire) != k) {
          std::this_thread::yield();
        }
        // No predicate short-cut on purpose: this thread MUST be released by
        // the notifier, so a lost wakeup is unambiguous.
        nf.prepare_wait(id);
        nf.commit_wait(id);
        woke.fetch_add(1, std::memory_order_release);
      }
    });
  }

  for(int k = 1; k <= K; ++k) {

    go.store(k, std::memory_order_release);

    // (1) force all threads into the committed waiter state -------------------
    auto t0 = clk::now();
    while(nf.num_waiters() != static_cast<size_t>(NW)) {
      if(over(t0, 4.0)) {
        fail("phase A: waiters never reached the committed state "
             "(prepare_wait did not register all waiters)");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    // let them actually park inside commit_wait
    std::this_thread::sleep_for(std::chrono::milliseconds(2));

    // (3a) nobody may have woken yet: no notification has been issued ---------
    const int before = (k - 1) * NW;
    if(woke.load(std::memory_order_acquire) != before) {
      fail("phase A: commit_wait returned although no notification was issued "
           "(waiter left the committed state on its own)");
    }

    // publish the notification -----------------------------------------------
    switch(k % 3) {
      case 0:  nf.notify_all();            break;
      case 1:  nf.notify_n(NW);            break;   // n >= size  => wake all
      default: nf.notify_n(NW + 2);        break;   // n >  size  => wake all
    }

    // (2)+(3b) exactly NW threads must wake, within a timeout -----------------
    t0 = clk::now();
    while(woke.load(std::memory_order_acquire) != k * NW) {
      if(over(t0, 4.0)) {
        std::fprintf(stderr,
          "  phase A cycle %d: expected %d wakeups, observed %d, "
          "num_waiters=%zu\n",
          k, k * NW, woke.load(std::memory_order_relaxed), nf.num_waiters());
        fail("phase A: LOST WAKEUP - notify did not release all committed waiters");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    if(nf.num_waiters() != 0) {
      fail("phase A: waiter count not restored to zero after all waiters woke");
    }
  }

  for(auto& t : ts) t.join();

  if(nf.num_waiters() != 0) {
    fail("phase A: waiter count leaked after all threads finished");
  }
}

// ---------------------------------------------------------------------------
// PHASE B
//
// Classic eventcount usage with a *handshake*: at most one token is
// outstanding, and the producer refuses to continue until it has been
// consumed.  This makes a single lost wakeup fatal (and therefore detectable)
// instead of being papered over by a later notification.
//
// The predicate ("produced") is updated with a plain relaxed store, so the
// store/load ordering between the predicate and the notifier state is exactly
// the Dekker pattern the notifier's seq_cst fences are supposed to protect.
// ---------------------------------------------------------------------------
static void phase_b(int mode, double budget) {

  tf::AtomicNotifier nf(NW);

  std::atomic<uint64_t> produced{0};   // predicate (producer-only plain store)
  std::atomic<uint64_t> consumed{0};
  std::atomic<int>      stop{0};
  std::atomic<int>      exited{0};

  auto try_take = [&]() -> bool {
    uint64_t c = consumed.load(std::memory_order_relaxed);
    for(;;) {
      const uint64_t p = produced.load(std::memory_order_relaxed);
      if(c >= p) return false;
      if(consumed.compare_exchange_weak(c, c + 1, std::memory_order_relaxed)) {
        return true;
      }
    }
  };

  std::vector<std::thread> ts;
  ts.reserve(NW);

  for(int id = 0; id < NW; ++id) {
    ts.emplace_back([&, id] {
      for(;;) {
        if(try_take())                              continue;
        if(stop.load(std::memory_order_relaxed))    break;
        nf.prepare_wait(id);
        if(try_take())                           { nf.cancel_wait(id); continue; }
        if(stop.load(std::memory_order_relaxed)) { nf.cancel_wait(id); break;    }
        nf.commit_wait(id);
      }
      exited.fetch_add(1, std::memory_order_release);
    });
  }

  const auto t_begin = clk::now();
  uint64_t i = 0;
  constexpr uint64_t T = 4000000;

  while(i < T) {

    if((i & 63u) == 0) {
      if(over(t_begin, budget) || clk::now() >= g_deadline) break;
    }

    ++i;
    produced.store(i, std::memory_order_relaxed);   // predicate := true

    switch(mode) {
      case 0:  nf.notify_one(); break;
      case 1:  nf.notify_all(); break;
      default: nf.notify_n(1);  break;
    }

    // handshake: the token MUST be picked up by somebody
    const auto t0 = clk::now();
    unsigned spins = 0;
    while(consumed.load(std::memory_order_relaxed) < i) {
      if((++spins & 511u) == 0) {
        if(over(t0, 4.0)) {
          std::fprintf(stderr,
            "  phase B (mode %d): token #%llu pending, consumed=%llu, "
            "num_waiters=%zu\n", mode,
            static_cast<unsigned long long>(i),
            static_cast<unsigned long long>(consumed.load(std::memory_order_relaxed)),
            nf.num_waiters());
          fail("phase B: LOST WAKEUP - produced token never consumed "
               "(waiters asleep while work is pending)");
        }
        std::this_thread::yield();
      }
    }
  }

  // teardown -----------------------------------------------------------------
  stop.store(1, std::memory_order_relaxed);
  const auto t0 = clk::now();
  while(exited.load(std::memory_order_acquire) != NW) {
    nf.notify_all();
    if(over(t0, 4.0)) {
      fail("phase B: waiters did not exit after stop + notify_all "
           "(lost wakeup during shutdown)");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  for(auto& t : ts) t.join();

  if(consumed.load(std::memory_order_relaxed) != produced.load(std::memory_order_relaxed)) {
    fail("phase B: token accounting mismatch (a token was lost)");
  }
  if(nf.num_waiters() != 0) {
    fail("phase B: waiter count leaked after all waiters exited");
  }
}

// ---------------------------------------------------------------------------

int main() {

  const auto t_start = clk::now();
  g_deadline = t_start + std::chrono::seconds(16);

  for(int round = 1; round <= 500; ++round) {

    // keep the worst case (a 4s timeout inside the round) well under 25s
    if(clk::now() > g_deadline - std::chrono::milliseconds(2500)) break;

    std::fprintf(stderr, "ROUND %d\n", round);

    phase_a();

    if(clk::now() > g_deadline - std::chrono::milliseconds(300)) break;

    const double remaining =
      std::chrono::duration<double>(g_deadline - clk::now()).count();
    const double budget = (remaining < 1.4) ? remaining : 1.4;

    phase_b((round - 1) % 3, budget);
  }

  std::fprintf(stderr, "no bug found (%.1fs)\n",
    std::chrono::duration<double>(clk::now() - t_start).count());

  return 0;
}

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
// Lost-wakeup stress test for tf::NonblockingNotifier
// ---------------------------------------------------------------------------

#include <algorithm>

namespace {

using clk = std::chrono::steady_clock;

inline void cpu_relax() {
#if defined(__i386__) || defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

} // namespace

int main() {

  const auto T0             = clk::now();
  const auto ROUND_DEADLINE = T0 + std::chrono::seconds(12);

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  const size_t W = std::max<size_t>(4, std::min<size_t>(8, static_cast<size_t>(hw)));

  tf::NonblockingNotifier notifier(W);

  std::atomic<long> work    {0};   // available items (the wait predicate)
  std::atomic<long> consumed{0};   // items actually taken
  std::atomic<bool> stop    {false};

  // consume one item if any (seq_cst throughout: keeps the test itself simple
  // and obviously correct w.r.t. the update-then-check protocol)
  auto try_take = [&]() -> bool {
    long w = work.load(std::memory_order_seq_cst);
    while(w > 0) {
      if(work.compare_exchange_weak(w, w - 1, std::memory_order_seq_cst,
                                              std::memory_order_seq_cst)) {
        return true;
      }
    }
    return false;
  };

  // ---------------- consumers: strict two-phase wait protocol ---------------
  std::vector<std::thread> consumers;
  consumers.reserve(W);
  for(size_t i = 0; i < W; ++i) {
    consumers.emplace_back([&, wid = i]() {
      for(;;) {
        if(try_take()) {
          consumed.fetch_add(1, std::memory_order_seq_cst);
          continue;                      // always re-check before waiting again
        }
        if(stop.load(std::memory_order_seq_cst)) {
          return;
        }
        notifier.prepare_wait(wid);
        if(work.load(std::memory_order_seq_cst) > 0 ||
           stop.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(wid);     // re-checks predicate at loop top
          continue;
        }
        notifier.commit_wait(wid);       // park; loop back and re-check
      }
    });
  }

  // ---------------- drain helpers ------------------------------------------
  auto wait_drain = [&](long target, clk::duration budget) -> bool {
    for(int i = 0; i < 4000; ++i) {                 // fast path: tight spin
      if(consumed.load(std::memory_order_seq_cst) >= target) return true;
      cpu_relax();
    }
    const auto dl = clk::now() + budget;
    int y = 0;
    while(consumed.load(std::memory_order_seq_cst) < target) {
      if(clk::now() >= dl) return false;
      if(++y < 64) std::this_thread::yield();
      else         std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
  };

  // returns true = fine, false = give up testing (slow machine, not a bug)
  auto check = [&](long target) -> bool {
    if(wait_drain(target, std::chrono::milliseconds(50))) return true;

    // Escalation: only a *complete* absence of progress counts as a bug.
    long last  = consumed.load(std::memory_order_seq_cst);
    auto tprog = clk::now();
    const auto cap = tprog + std::chrono::seconds(8);
    bool stalled = false;
    for(;;) {
      long c    = consumed.load(std::memory_order_seq_cst);
      auto now  = clk::now();
      if(c >= target) return true;
      if(c != last) { last = c; tprog = now; }
      if(now - tprog > std::chrono::milliseconds(2500)) { stalled = true; break; }
      if(now > cap)                                     { stalled = false; break; }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    if(!stalled) {
      std::fprintf(stderr, "WARNING: progress is extremely slow; stopping rounds\n");
      return false;
    }

    long   pending = work.load(std::memory_order_seq_cst);
    size_t parked  = notifier.num_waiters();
    notifier.notify_all();                        // rescue attempt
    bool rescued = wait_drain(target, std::chrono::seconds(2));

    char buf[400];
    std::snprintf(buf, sizeof(buf),
      "lost wakeup: no consumption progress for 2.5s while %ld item(s) were pending "
      "(%zu of %zu waiters parked, consumed=%ld, expected=%ld); a later explicit "
      "notify_all() %s the parked waiters",
      pending, parked, W,
      consumed.load(std::memory_order_seq_cst), target,
      rescued ? "released" : "did NOT release");
    fail(buf);
    return false;
  };

  auto do_notify = [&](int nm) {
    switch(nm) {
      case 0:  notifier.notify_n(1);  break;   // prime suspect
      case 1:  notifier.notify_one(); break;
      case 2:  notifier.notify_n(2);  break;
      default: notifier.notify_all(); break;
    }
  };

  // ---------------- rounds --------------------------------------------------
  static const int NTAB[12] = {0,0,0,1,0,0,0,2,0,0,1,3};

  long produced   = 0;
  long round      = 0;
  bool abort_test = false;

  for(round = 1; !abort_test; ++round) {

    if(clk::now() > ROUND_DEADLINE) { --round; break; }

    std::fprintf(stderr, "ROUND %ld\n", round);

    const int nm   = NTAB[round % 12];
    const int mode = static_cast<int>(round % 3);

    if(mode == 0) {
      // -------- mode A: ping-pong; each item races with one commit_wait -----
      const int ITEMS = 96;
      for(int i = 0; i < ITEMS; ++i) {
        int d = static_cast<int>((round * 11 + i * 7) % 96);
        for(int k = 0; k < d; ++k) cpu_relax();
        work.fetch_add(1, std::memory_order_seq_cst);
        ++produced;
        do_notify(nm);
        if(!check(produced)) { abort_test = true; break; }
      }
    }
    else if(mode == 1) {
      // -------- mode B: jittered burst, drained at the end ------------------
      const int ITEMS = 48;
      for(int i = 0; i < ITEMS; ++i) {
        int d = static_cast<int>((round * 5 + i * 3) % 24);
        for(int k = 0; k < d; ++k) cpu_relax();
        work.fetch_add(1, std::memory_order_seq_cst);
        ++produced;
        do_notify(nm);
      }
      if(!check(produced)) abort_test = true;
    }
    else {
      // -------- mode C: parking storm + swept probe -------------------------
      const int CYCLES = 16;
      for(int c = 0; c < CYCLES; ++c) {
        // let everybody park first (bounded, never fails here)
        auto dl = clk::now() + std::chrono::milliseconds(5);
        while(notifier.num_waiters() < W && clk::now() < dl) {
          std::this_thread::yield();
        }
        // wake them all: W simultaneous wake/drain/re-park cycles
        work.fetch_add(static_cast<long>(W), std::memory_order_seq_cst);
        produced += static_cast<long>(W);
        notifier.notify_all();

        // sweep the probe across the re-parking window (~0..25us)
        int d = static_cast<int>(((round * 13 + c * 37) % 64) * 24);
        for(int k = 0; k < d; ++k) cpu_relax();

        work.fetch_add(1, std::memory_order_seq_cst);
        ++produced;
        do_notify(nm);

        if(!check(produced)) { abort_test = true; break; }
      }
    }
  }

  // ---------------- shutdown (guaranteed to make progress) ------------------
  stop.store(true, std::memory_order_seq_cst);
  std::atomic<bool> rescuer_stop{false};
  std::thread rescuer([&]() {
    while(!rescuer_stop.load(std::memory_order_relaxed)) {
      notifier.notify_all();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  });
  for(auto& t : consumers) t.join();
  rescuer_stop.store(true, std::memory_order_relaxed);
  rescuer.join();

  if(consumed.load() != produced || work.load() != 0) {
    fail("items were produced but never consumed (stranded work at shutdown)");
  }

  std::fprintf(stderr, "no bug found: %ld rounds, %ld items\n", round, produced);
  return 0;
}

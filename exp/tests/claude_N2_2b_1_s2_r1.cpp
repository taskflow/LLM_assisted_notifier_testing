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

#include <cstdint>

// ---------------------------------------------------------------------------
// The two-phase protocol of NonblockingNotifier is ticket based:
//
//   prepare_wait(wid) -> takes ticket t (= #outstanding prewaiters) and
//                        remembers the epoch E seen at that moment.
//   commit_wait(wid)  -> may only act once the state epoch reaches E + t,
//                        and then advances the epoch by one.
//   cancel_wait(wid)  -> same: it resolves ticket t and therefore *must*
//                        advance the epoch by one as well, otherwise the
//                        holder of ticket t+1 waits forever for its turn.
//   notify_*()        -> resolves the oldest outstanding ticket by advancing
//                        the epoch.
//
// PART A drives this hand-over deterministically: K threads take tickets
// 0..K-1 in order, then main makes them resolve strictly in ticket order,
// mixing cancel_wait() and commit_wait() and always placing at least one
// cancel_wait() *before* the last ticket.  Every step is observable
// (cancel -> thread returns; commit -> num_waiters() grows), so a broken
// hand-over shows up as a bounded-time stall instead of a silent pass.
//
// PART B is a realistic predicate/producer stress test: workers do
// "check predicate -> prepare_wait -> re-check -> cancel_wait or commit_wait"
// while several producers publish work items and notify concurrently.  With a
// correct notifier it is impossible for work to stay pending while all workers
// sleep, so a stall within the timeout is a genuine lost wakeup.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;
using ms  = std::chrono::milliseconds;

template <typename F>
bool wait_until_true(F&& f, ms tmo) {
  const auto t0 = clk::now();
  long spins = 0;
  for(;;) {
    if(f()) return true;
    if(clk::now() - t0 > tmo) return f();      // one last chance
    if(++spins < 2048) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

inline void spin_until_ge(const std::atomic<int>& v, int target) {
  long s = 0;
  while(v.load(std::memory_order_acquire) < target) {
    if(++s < 2048) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

} // namespace

int main() {

  char msg[512];
  int  round_no = 0;
  uint64_t rng  = 0x243F6A8885A308D3ull;
  auto rnd = [&rng]() -> uint64_t {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
  };

  // =========================== PART A ======================================
  // deterministic prewait-ticket hand-over (cancel_wait / commit_wait mix)
  {
    const auto T0 = clk::now();
    for(int r = 0; r < 400; ++r) {

      if(clk::now() - T0 > ms(5000)) break;

      ++round_no;
      std::fprintf(stderr, "ROUND %d\n", round_no);

      const size_t K = 2 + static_cast<size_t>(rnd() % 4);   // 2..5 tickets
      int act[8];                                            // 1 = cancel
      for(size_t i = 0; i < K; ++i) act[i] = static_cast<int>(rnd() & 1);
      bool has_early_cancel = false;
      for(size_t i = 0; i + 1 < K; ++i) {
        if(act[i] == 1) { has_early_cancel = true; break; }
      }
      // guarantee at least one cancel_wait() that is NOT the last ticket:
      // somebody must depend on the turn it has to hand over.
      if(!has_early_cancel) act[static_cast<size_t>(rnd() % (K - 1))] = 1;

      tf::NonblockingNotifier notifier(K);

      std::atomic<int> prepared {0};
      std::atomic<int> go       {-1};
      std::atomic<int> done[8];
      for(size_t i = 0; i < 8; ++i) done[i].store(0, std::memory_order_relaxed);

      std::vector<std::thread> ths;
      ths.reserve(K);
      for(size_t i = 0; i < K; ++i) {
        ths.emplace_back([&, i] {
          // (a) take tickets strictly in order 0,1,2,...,K-1
          spin_until_ge(prepared, static_cast<int>(i));
          notifier.prepare_wait(i);
          prepared.store(static_cast<int>(i) + 1, std::memory_order_release);
          // (b) resolve the ticket when main allows it (again in order)
          spin_until_ge(go, static_cast<int>(i));
          if(act[i]) notifier.cancel_wait(i);
          else       notifier.commit_wait(i);
          done[i].store(1, std::memory_order_release);
        });
      }

      if(!wait_until_true([&] {
            return prepared.load(std::memory_order_acquire) == static_cast<int>(K);
          }, ms(3000))) {
        std::snprintf(msg, sizeof(msg),
          "prepare_wait() chain stalled: only %d of %zu tickets were taken",
          prepared.load(), K);
        fail(msg);
      }

      // resolve ticket by ticket; every resolution must be observable
      size_t committed = 0;
      for(size_t i = 0; i < K; ++i) {

        go.store(static_cast<int>(i), std::memory_order_release);

        if(act[i]) {   // cancel_wait() must return once its turn has come
          if(!wait_until_true([&] {
                return done[i].load(std::memory_order_acquire) == 1;
              }, ms(2000))) {
            std::snprintf(msg, sizeof(msg),
              "STUCK in cancel_wait(): ticket %zu of %zu does not resolve even "
              "though every preceding ticket already resolved - a preceding "
              "cancel_wait() failed to hand over its turn (epoch not advanced)",
              i, K);
            fail(msg);
          }
        }
        else {         // commit_wait() must park -> becomes a committed waiter
          ++committed;
          const size_t expect = committed;
          if(!wait_until_true([&] {
                return notifier.num_waiters() == expect ||
                       done[i].load(std::memory_order_acquire) == 1;
              }, ms(2000))) {
            std::snprintf(msg, sizeof(msg),
              "STUCK in commit_wait(): ticket %zu of %zu never became a "
              "committed waiter (num_waiters()=%zu, expected %zu) - a preceding "
              "cancel_wait() failed to hand over its turn (epoch not advanced)",
              i, K, notifier.num_waiters(), expect);
            fail(msg);
          }
        }
      }

      // release every committed waiter
      const auto trel = clk::now();
      for(;;) {
        bool all = true;
        for(size_t i = 0; i < K; ++i) {
          if(done[i].load(std::memory_order_acquire) == 0) { all = false; break; }
        }
        if(all) break;
        if(clk::now() - trel > ms(3000)) {
          std::snprintf(msg, sizeof(msg),
            "LOST WAKEUP: notify_all() failed to release all committed waiters "
            "(still committed: %zu of %zu tickets)", notifier.num_waiters(), K);
          fail(msg);
        }
        notifier.notify_all();
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }

      for(auto& t : ths) t.join();

      if(notifier.num_waiters() != 0) {
        std::snprintf(msg, sizeof(msg),
          "inconsistent state: %zu committed waiters left at end of round",
          notifier.num_waiters());
        fail(msg);
      }
    }
  }

  // =========================== PART B ======================================
  // predicate-driven stress: cancels/commits racing with concurrent notifies
  {
    unsigned hw = std::thread::hardware_concurrency();
    size_t N = hw ? static_cast<size_t>(hw) * 2 : 8;
    if(N > 16) N = 16;
    if(N < 4)  N = 4;

    tf::NonblockingNotifier notifier(N);

    std::atomic<long>   pending  {0};
    std::atomic<long>   posted   {0};
    std::atomic<long>   consumed {0};
    std::atomic<bool>   stop     {false};
    std::atomic<size_t> exited   {0};

    auto try_take = [&]() -> bool {
      long v = pending.load(std::memory_order_relaxed);
      while(v > 0) {
        if(pending.compare_exchange_weak(v, v - 1,
             std::memory_order_acq_rel, std::memory_order_relaxed)) {
          return true;
        }
      }
      return false;
    };

    std::vector<std::thread> ws;
    ws.reserve(N);
    for(size_t id = 0; id < N; ++id) {
      ws.emplace_back([&, id] {
        for(;;) {
          if(try_take()) {
            consumed.fetch_add(1, std::memory_order_acq_rel);
            continue;
          }
          if(stop.load(std::memory_order_acquire)) break;

          notifier.prepare_wait(id);                 // enter prewait (ticket!)
          if(try_take()) {                           // predicate became true
            notifier.cancel_wait(id);                // <-- the untested path
            consumed.fetch_add(1, std::memory_order_acq_rel);
            continue;
          }
          if(stop.load(std::memory_order_acquire)) {
            notifier.cancel_wait(id);
            break;
          }
          notifier.commit_wait(id);
        }
        exited.fetch_add(1, std::memory_order_acq_rel);
      });
    }

    const auto T0 = clk::now();
    for(int r = 0; r < 400; ++r) {

      if(clk::now() - T0 > ms(8000)) break;

      ++round_no;
      std::fprintf(stderr, "ROUND %d\n", round_no);

      const long M = 128;               // items per producer
      const int  P = 3;                 // concurrent producers
      std::atomic<bool> go {false};
      std::vector<std::thread> ps;
      ps.reserve(P);

      for(int p = 0; p < P; ++p) {
        ps.emplace_back([&, p] {
          uint64_t s = 0x9E3779B97F4A7C15ull + 7919ull * p + 104729ull * r;
          while(!go.load(std::memory_order_acquire)) std::this_thread::yield();
          for(long k = 0; k < M; ++k) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            const unsigned mode = static_cast<unsigned>(s % 3);
            if(mode == 0) {
              posted.fetch_add(1, std::memory_order_acq_rel);
              pending.fetch_add(1, std::memory_order_acq_rel);
              notifier.notify_one();
            }
            else if(mode == 1) {
              posted.fetch_add(1, std::memory_order_acq_rel);
              pending.fetch_add(1, std::memory_order_acq_rel);
              notifier.notify_n(1 + static_cast<size_t>((s >> 20) % 3));
            }
            else {
              posted.fetch_add(2, std::memory_order_acq_rel);
              pending.fetch_add(2, std::memory_order_acq_rel);
              notifier.notify_n(2);
            }
            if(((s >> 40) & 7u) == 0) std::this_thread::yield();
          }
        });
      }

      go.store(true, std::memory_order_release);
      for(auto& t : ps) t.join();

      const long tgt = posted.load(std::memory_order_acquire);
      if(!wait_until_true([&] {
            return consumed.load(std::memory_order_acquire) >= tgt;
          }, ms(3000))) {
        std::snprintf(msg, sizeof(msg),
          "LOST WAKEUP / STALL: %ld of %ld published items consumed, %ld still "
          "pending while %zu workers stay parked",
          consumed.load(), tgt, pending.load(), notifier.num_waiters());
        fail(msg);
      }
      if(consumed.load(std::memory_order_acquire) > tgt) {
        fail("consumed more items than were published (state corruption)");
      }
    }

    // ---- shutdown ---------------------------------------------------------
    stop.store(true, std::memory_order_release);
    const auto ts = clk::now();
    while(exited.load(std::memory_order_acquire) < N) {
      if(clk::now() - ts > ms(3000)) {
        std::snprintf(msg, sizeof(msg),
          "LOST WAKEUP at shutdown: only %zu of %zu workers woke up "
          "(num_waiters=%zu, pending=%ld)",
          exited.load(), N, notifier.num_waiters(), pending.load());
        fail(msg);
      }
      notifier.notify_all();
      std::this_thread::sleep_for(ms(1));
    }
    for(auto& t : ws) t.join();

    if(notifier.num_waiters() != 0) {
      fail("committed waiters left behind after shutdown");
    }
  }

  std::fprintf(stderr,
    "no lost wakeup detected (%d rounds)\n", round_no);

  return 0;
}

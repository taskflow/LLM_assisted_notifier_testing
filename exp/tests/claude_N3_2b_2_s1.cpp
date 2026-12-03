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
#include <cstdint>

namespace stress {

using Clock = std::chrono::steady_clock;

inline void cpu_pause() {
#if defined(__i386__) || defined(__x86_64__)
  __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline std::uint64_t xorshift(std::uint64_t& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

inline void spin(std::uint64_t n) {
  for (std::uint64_t i = 0; i < n; ++i) cpu_pause();
}

// cache-line isolated per-thread predicate
struct alignas(64) Flag {
  std::atomic<int> v{0};
};

struct Shared {
  tf::NonblockingNotifier* nf {nullptr};
  Flag*                    flags {nullptr};
  unsigned                 C {0};
  alignas(64) std::atomic<int>      pending    {0};  // phase-0 work items
  alignas(64) std::atomic<int>      round_done {0};
  alignas(64) std::atomic<int>      mode       {0};  // 0 = items, 1 = per-thread flags
  alignas(64) std::atomic<int>      stop       {0};
  alignas(64) std::atomic<unsigned> arrived    {0};
  alignas(64) std::atomic<unsigned> gen        {0};
};

// --- simple generation barrier: consumers park here between rounds ---------
void barrier_wait(Shared* S) {
  unsigned g = S->gen.load(std::memory_order_acquire);
  S->arrived.fetch_add(1u, std::memory_order_acq_rel);
  while (S->gen.load(std::memory_order_acquire) == g) {
    S->gen.wait(g, std::memory_order_acquire);
  }
}

bool wait_all_arrived(Shared* S, Clock::time_point deadline) {
  int n = 0;
  while (S->arrived.load(std::memory_order_acquire) < S->C) {
    if (Clock::now() > deadline) return false;
    if      (n < 512)  cpu_pause();
    else if (n < 1024) std::this_thread::yield();
    else               std::this_thread::sleep_for(std::chrono::microseconds(200));
    ++n;
  }
  return true;
}

void release_all(Shared* S) {
  S->arrived.store(0u, std::memory_order_relaxed);
  S->gen.fetch_add(1u, std::memory_order_release);
  S->gen.notify_all();
}

// --- consumer: uses exactly the documented two-phase wait protocol ---------
void consumer(Shared* S, unsigned id) {
  for (;;) {
    barrier_wait(S);
    if (S->stop.load(std::memory_order_acquire)) return;

    if (S->mode.load(std::memory_order_acquire) == 0) {
      // ---- work-item mode -------------------------------------------------
      for (;;) {
        int  p    = S->pending.load(std::memory_order_seq_cst);
        bool took = false;
        while (p > 0) {
          if (S->pending.compare_exchange_weak(p, p - 1,
                std::memory_order_seq_cst, std::memory_order_seq_cst)) {
            took = true;
            break;
          }
        }
        if (took) continue;                                   // act()
        if (S->round_done.load(std::memory_order_seq_cst) != 0) break;

        S->nf->prepare_wait(id);
        if (S->pending.load(std::memory_order_seq_cst) > 0 ||
            S->round_done.load(std::memory_order_seq_cst) != 0) {
          S->nf->cancel_wait(id);
          continue;
        }
        S->nf->commit_wait(id);
      }
    }
    else {
      // ---- per-thread flag mode (broadcast tests) -------------------------
      while (S->flags[id].v.load(std::memory_order_seq_cst) == 0) {
        S->nf->prepare_wait(id);
        if (S->flags[id].v.load(std::memory_order_seq_cst) != 0) {
          S->nf->cancel_wait(id);
          break;
        }
        S->nf->commit_wait(id);
      }
    }
  }
}

} // namespace stress

// ---------------------------------------------------------------------------
int main() {

  using namespace stress;

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;
  unsigned C = 2u * hc;               // deliberate oversubscription
  if (C < 6u)  C = 6u;
  if (C > 16u) C = 16u;

  // intentionally leaked: fail() calls exit() while threads may still be parked
  Shared* S = new Shared();
  S->C     = C;
  S->flags = new Flag[C];
  S->nf    = new tf::NonblockingNotifier(C + 1);  // +1 => notify_n(C) is not notify_all

  std::vector<std::thread> th;
  th.reserve(C);
  for (unsigned i = 0; i < C; ++i) th.emplace_back(consumer, S, i);

  // wait for all consumers to reach the barrier the first time
  if (!wait_all_arrived(S, Clock::now() + std::chrono::seconds(10))) {
    fail("consumer threads failed to start (should never happen)");
  }

  const auto t0        = Clock::now();
  const auto budget    = std::chrono::milliseconds(15000);
  const auto stall_lim = std::chrono::seconds(3);

  std::uint64_t rng   = 0x2545F4914F6CDD1Dull;
  unsigned long round = 0;
  const char*   msg   = "lost wakeup";

  for (; round < 5000000UL; ++round) {

    if (Clock::now() - t0 > budget) break;

    std::fprintf(stderr, "ROUND %lu\n", round);

    // ---- set up the round while every consumer is parked on the barrier ---
    int phase = int(round & 3u);
    S->pending.store(0, std::memory_order_relaxed);
    S->round_done.store(0, std::memory_order_relaxed);
    for (unsigned i = 0; i < C; ++i) S->flags[i].v.store(0, std::memory_order_relaxed);
    S->mode.store(phase == 0 ? 0 : 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    release_all(S);

    if (phase == 0) {
      // ---- producer / consumer ping-pong: hits the prepare/commit window --
      msg = "lost wakeup: after round_done was published and notify_all() was "
            "called, at least one waiter stayed parked";
      const int M = 48;
      for (int i = 0; i < M; ++i) {

        spin(xorshift(rng) & 0x3ffu);   // sweep arrival time across the window

        if ((i & 3) == 3) {
          int k = 2 + int(xorshift(rng) % 3u);           // burst of 2..4 items
          S->pending.fetch_add(k, std::memory_order_seq_cst);
          S->nf->notify_n(static_cast<size_t>(k));
        }
        else {
          S->pending.fetch_add(1, std::memory_order_seq_cst);
          S->nf->notify_one();
        }

        auto dl = Clock::now() + stall_lim;
        int  n  = 0;
        while (S->pending.load(std::memory_order_seq_cst) != 0) {
          if (Clock::now() > dl) {
            fail("lost wakeup: work item(s) published with a seq_cst store followed "
                 "by notify_one()/notify_n(), but no waiter ever woke up to consume "
                 "them (all consumers remained parked)");
          }
          if      (n < 256) cpu_pause();
          else if (n < 512) std::this_thread::yield();
          else              std::this_thread::sleep_for(std::chrono::microseconds(100));
          ++n;
        }
      }
      S->round_done.store(1, std::memory_order_seq_cst);
      S->nf->notify_all();
    }
    else {
      // ---- broadcast tests: every one of the C waiters must come back -----
      if (round & 4u) {
        // make sure all C waiters are committed & parked on the stack
        auto dl2 = Clock::now() + std::chrono::milliseconds(300);
        while (S->nf->num_waiters() < static_cast<size_t>(C) && Clock::now() < dl2) {
          std::this_thread::yield();
        }
      }
      else {
        // land the notification inside the pre-wait / commit window instead
        spin(xorshift(rng) & 0xfffu);
      }

      for (unsigned i = 0; i < C; ++i) {
        S->flags[i].v.store(1, std::memory_order_seq_cst);
      }

      if (phase == 1) {
        msg = "lost wakeup: notify_n(C) failed to wake all C waiters whose "
              "predicates were published before the call";
        S->nf->notify_n(static_cast<size_t>(C));
      }
      else if (phase == 2) {
        msg = "lost wakeup: notify_all() failed to wake all waiters whose "
              "predicates were published before the call";
        S->nf->notify_all();
      }
      else {
        msg = "lost wakeup: C successive notify_one() calls failed to wake all C "
              "waiters whose predicates were published before the calls";
        for (unsigned i = 0; i < C; ++i) S->nf->notify_one();
      }
    }

    // ---- completion check for THIS round ---------------------------------
    if (!wait_all_arrived(S, Clock::now() + stall_lim)) {
      fail(msg);
    }
  }

  // ---- shutdown ----------------------------------------------------------
  S->stop.store(1, std::memory_order_release);
  release_all(S);
  for (auto& t : th) t.join();

  std::fprintf(stderr, "no bug found after %lu rounds (%u consumer threads)\n",
               round, C);
  return 0;
}

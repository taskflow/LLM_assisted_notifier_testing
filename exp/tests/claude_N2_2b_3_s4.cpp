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
// Test: interleave a notification into the prepare_wait -> commit_wait window.
//
// A waiter follows the documented two-phase protocol:
//
//   prepare_wait(wid);
//   if (predicate) cancel_wait(wid); else commit_wait(wid);
//
// A notifier does:
//
//   predicate = true;
//   notify_*();
//
// Contract that must hold for *every* interleaving: the waiter either observes
// the predicate (and cancels), or the notifier observes the pre-waiter / the
// committed waiter and wakes it.  It is impossible for both to miss each other,
// hence the waiter must always make progress.  A wake-up lost in the
// prepare/commit window shows up here as a waiter that never returns.
//
// Conversely, without any notification a committed waiter must stay parked
// (std::atomic::wait only returns when the value actually changed), which is
// checked on dedicated "silent" rounds.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline void spin(unsigned n) {
  for (unsigned i = 0; i < n; ++i) cpu_relax();
}

constexpr size_t   NOTIFIER_CAPACITY   = 8;   // waiters supported by notifier
constexpr size_t   NUM_WAITER_THREADS  = 3;   // waiter threads we spawn
constexpr uint64_t PHASE1_ROUNDS       = 8000;  // 1 active waiter
constexpr uint64_t PHASE2_ROUNDS       = 4000;  // 3 active waiters
constexpr uint64_t TOTAL_ROUNDS        = PHASE1_ROUNDS + PHASE2_ROUNDS;
constexpr uint64_t SILENT_EVERY        = 400;   // "no notification" rounds
constexpr int      SILENT_SLEEP_MS     = 20;

// modes
//  0 : notify exactly inside the prepare/commit window (no extra delay)
//  1 : notify shortly after the window opened (waiter may be committing/parking)
//  2 : notify immediately, likely before prepare_wait even runs
//  3 : notify after a pseudo-random delay (unsynchronized interleaving)
//  4 : do not notify at first; verify waiters stay parked, then release them
struct Shared {
  tf::NonblockingNotifier* nf = nullptr;
  std::atomic<uint64_t> round{0};
  std::atomic<int>      num_active{1};
  std::atomic<int>      mode{0};
  std::atomic<int>      kind{0};
  std::atomic<unsigned> wdelay{0};
  std::atomic<unsigned> ndelay{0};
  std::atomic<int>      pred{0};
  std::atomic<int>      in_window{0};
  std::atomic<int>      waiters_done{0};
  std::atomic<int>      notifier_done{0};
  std::atomic<bool>     stop{false};
};

// returns false if the worker should terminate
bool wait_for_round(Shared* s, uint64_t r) {
  unsigned spins = 0;
  while (s->round.load(std::memory_order_acquire) < r) {
    if (s->stop.load(std::memory_order_acquire)) return false;
    if (((++spins) & 127u) == 0) std::this_thread::yield();
    else cpu_relax();
  }
  return !s->stop.load(std::memory_order_acquire);
}

void waiter_main(Shared* s, size_t wid, uint64_t total) {
  for (uint64_t r = 1; r <= total; ++r) {
    if (!wait_for_round(s, r)) return;
    if (wid >= static_cast<size_t>(s->num_active.load(std::memory_order_relaxed))) {
      continue;  // inactive this round
    }
    const unsigned d = s->wdelay.load(std::memory_order_relaxed);

    // ---- two-phase wait protocol ----
    s->nf->prepare_wait(wid);
    // announce: we are now inside the prepare_wait -> commit_wait window
    s->in_window.fetch_add(1, std::memory_order_release);
    spin(d);                              // widen the window
    if (s->pred.load(std::memory_order_seq_cst) != 0) {
      s->nf->cancel_wait(wid);
    }
    else {
      s->nf->commit_wait(wid);            // must not be lost
    }
    // ---------------------------------

    s->waiters_done.fetch_add(1, std::memory_order_release);
  }
}

void notifier_main(Shared* s, uint64_t total) {
  for (uint64_t r = 1; r <= total; ++r) {
    if (!wait_for_round(s, r)) return;

    const int mode = s->mode.load(std::memory_order_relaxed);
    const int kind = s->kind.load(std::memory_order_relaxed);
    const int na   = s->num_active.load(std::memory_order_relaxed);

    if (mode == 0 || mode == 1 || mode == 4) {
      // bounded wait until every active waiter is inside the window
      const auto lim = clk::now() + std::chrono::milliseconds(500);
      unsigned spins = 0;
      while (s->in_window.load(std::memory_order_acquire) < na) {
        if (((++spins) & 255u) == 0) {
          if (clk::now() > lim) break;
          std::this_thread::yield();
        }
        else {
          cpu_relax();
        }
      }
    }

    if (mode == 1 || mode == 3) {
      spin(s->ndelay.load(std::memory_order_relaxed));
    }

    if (mode == 4) {
      // Nothing has been notified and the predicate is false, so every active
      // waiter must be (or become) parked inside commit_wait and stay there.
      std::this_thread::sleep_for(std::chrono::milliseconds(SILENT_SLEEP_MS));
      if (s->waiters_done.load(std::memory_order_acquire) != 0) {
        fail("commit_wait returned although nothing was notified "
             "(spurious wake-up / bogus epoch handling in the "
             "prepare_wait->commit_wait transition)");
      }
      s->pred.store(1, std::memory_order_seq_cst);
      s->nf->notify_all();                 // release them again
    }
    else {
      s->pred.store(1, std::memory_order_seq_cst);
      switch (kind) {
        case 0:  s->nf->notify_one();                            break;
        case 1:  s->nf->notify_all();                            break;
        default: s->nf->notify_n(static_cast<size_t>(na));       break;
      }
    }

    s->notifier_done.store(1, std::memory_order_release);
  }
}

}  // namespace

int main() {

  tf::NonblockingNotifier nf(NOTIFIER_CAPACITY);

  Shared s;
  s.nf = &nf;

  std::vector<std::thread> threads;
  threads.reserve(NUM_WAITER_THREADS + 1);
  for (size_t i = 0; i < NUM_WAITER_THREADS; ++i) {
    threads.emplace_back(waiter_main, &s, i, TOTAL_ROUNDS);
  }
  threads.emplace_back(notifier_main, &s, TOTAL_ROUNDS);

  const auto t0 = clk::now();
  const auto global_deadline = t0 + std::chrono::seconds(13);

  for (uint64_t r = 1; r <= TOTAL_ROUNDS; ++r) {

    if (clk::now() > global_deadline) break;   // keep total runtime bounded

    std::fprintf(stderr, "ROUND %llu\n", static_cast<unsigned long long>(r));

    const int na   = (r <= PHASE1_ROUNDS) ? 1 : static_cast<int>(NUM_WAITER_THREADS);
    const int mode = (r % SILENT_EVERY == 0) ? 4 : static_cast<int>(r % 4);
    // with several waiters, a single notify_one would legitimately wake only
    // one of them, so use the "wake everybody" flavours there
    const int kind = (na == 1) ? static_cast<int>(r % 3)
                               : (1 + static_cast<int>(r % 2));

    s.num_active.store(na, std::memory_order_relaxed);
    s.mode.store(mode, std::memory_order_relaxed);
    s.kind.store(kind, std::memory_order_relaxed);
    s.wdelay.store(static_cast<unsigned>((r * 7u) % 97u), std::memory_order_relaxed);
    s.ndelay.store(static_cast<unsigned>((r * 13u) % 211u), std::memory_order_relaxed);
    s.pred.store(0, std::memory_order_relaxed);
    s.in_window.store(0, std::memory_order_relaxed);
    s.waiters_done.store(0, std::memory_order_relaxed);
    s.notifier_done.store(0, std::memory_order_relaxed);

    s.round.store(r, std::memory_order_release);   // start the round

    const auto round_deadline = clk::now() + std::chrono::seconds(5);
    unsigned spins = 0;
    for (;;) {
      const int wd = s.waiters_done.load(std::memory_order_acquire);
      const int nd = s.notifier_done.load(std::memory_order_acquire);
      if (wd >= na && nd == 1) break;
      if (clk::now() > round_deadline) {
        if (wd < na) {
          fail("lost wake-up: a waiter never returned from commit_wait after a "
               "notification was interleaved between prepare_wait and commit_wait");
        }
        fail("notifier thread did not complete its notification in time "
             "(stuck notify_* while a waiter sits in the prepare/commit window)");
      }
      if (((++spins) & 127u) == 0) std::this_thread::yield();
      else cpu_relax();
    }

    if (nf.num_waiters() != 0) {
      fail("notifier still reports committed waiters after every waiter "
           "returned from commit_wait/cancel_wait (waiter left in the wait set)");
    }
  }

  // shut the workers down cleanly (all rounds are quiesced at this point)
  s.stop.store(true, std::memory_order_release);
  s.round.store(TOTAL_ROUNDS + 1, std::memory_order_release);
  for (auto& t : threads) t.join();

  return 0;
}

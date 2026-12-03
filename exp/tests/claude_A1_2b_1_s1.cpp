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
// Stress test for lost wakeups in tf::AtomicNotifier.
//
// Every round runs three kinds of phases:
//
//  (A) "commit-all"     : all N threads are driven into the *committed* waiter
//                         state (prepare_wait -> commit_wait, blocked, waiter
//                         count == N observed through num_waiters()).  Only
//                         then the predicate is set and notify_all() is
//                         issued.  Exactly N threads must wake up, within a
//                         timeout; a timeout is a lost wakeup / deadlock.
//
//  (B) "commit-partial" : same forced committed state, but notify_n(k) with
//                         1 <= k < N is issued first.  At least k waiters must
//                         wake, then notify_all() must wake the rest, for a
//                         total of exactly N wakeups.
//
//  (C) "race"           : the documented waiting protocol
//                            prepare_wait / re-check predicate / commit_wait
//                         is executed by all N threads in lockstep, while the
//                         main thread sets the predicate and issues a *single*
//                         notify_all() at a randomized offset, so that the
//                         predicate store races with prepare_wait.  A correct
//                         (Dekker-style, seq_cst fenced) notifier can never
//                         lose such a wakeup; a missing/weakened fence can,
//                         which shows up as threads stuck in commit_wait and
//                         is caught by the timeout.
// ---------------------------------------------------------------------------

#include <cstdint>
#include <cstring>
#include <algorithm>

namespace {

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline uint64_t xs(uint64_t& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

constexpr int MODE_COMMIT = 0;
constexpr int MODE_RACE   = 1;

size_t              NT       = 4;         // number of worker threads
tf::AtomicNotifier* NOTIFIER = nullptr;   // never destroyed on purpose

std::atomic<uint64_t> g_gen{0};      // phase generation
std::atomic<int>      g_mode{MODE_COMMIT};
std::atomic<size_t>   g_prepared{0}; // threads that finished prepare_wait
std::atomic<size_t>   g_ready{0};    // threads parked at the race barrier
std::atomic<size_t>   g_woken{0};    // threads that returned from commit_wait
std::atomic<size_t>   g_done{0};     // threads that finished the phase
std::atomic<bool>     g_start{false};
std::atomic<uint64_t> g_pred{0};     // the user predicate (>= gen means "go")
std::atomic<bool>     g_stop{false};

char g_msg[512];

template <typename F>
bool wait_for(F f, milliseconds tmo) {
  const auto t0 = clk::now();
  unsigned spins = 0;
  while(!f()) {
    if(spins < 4000u) { ++spins; cpu_relax(); continue; }
    if(clk::now() - t0 > tmo) return false;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
  return true;
}

void worker(size_t id) {
  uint64_t g    = 1;
  uint64_t seed = 0x9E3779B97F4A7C15ull * (id + 1) + 1;

  for(;;) {

    // ---- wait for the next phase ----------------------------------------
    unsigned spins = 0;
    while(g_gen.load(std::memory_order_acquire) < g) {
      if(g_stop.load(std::memory_order_relaxed)) return;
      if(++spins % 8192u == 0) std::this_thread::yield(); else cpu_relax();
    }
    if(g_stop.load(std::memory_order_acquire)) return;

    const int mode = g_mode.load(std::memory_order_relaxed);

    if(mode == MODE_COMMIT) {
      // forced committed waiter: no predicate check at all, so the thread
      // *must* be released by a notification
      NOTIFIER->prepare_wait(id);
      g_prepared.fetch_add(1, std::memory_order_release);
      NOTIFIER->commit_wait(id);
      g_woken.fetch_add(1, std::memory_order_release);
    }
    else {
      // documented protocol, racing with the notifier
      g_ready.fetch_add(1, std::memory_order_release);
      spins = 0;
      while(!g_start.load(std::memory_order_acquire)) {
        if(++spins % 8192u == 0) std::this_thread::yield(); else cpu_relax();
      }
      unsigned d = static_cast<unsigned>(xs(seed) & 127u);
      while(d--) cpu_relax();

      if(g_pred.load(std::memory_order_seq_cst) < g) {
        NOTIFIER->prepare_wait(id);
        if(g_pred.load(std::memory_order_seq_cst) >= g) {
          NOTIFIER->cancel_wait(id);
        }
        else {
          NOTIFIER->commit_wait(id);
          g_woken.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }

    g_done.fetch_add(1, std::memory_order_release);
    ++g;
  }
}

void reset_phase(int mode) {
  g_prepared.store(0, std::memory_order_relaxed);
  g_ready.store(0, std::memory_order_relaxed);
  g_woken.store(0, std::memory_order_relaxed);
  g_done.store(0, std::memory_order_relaxed);
  g_start.store(false, std::memory_order_relaxed);
  g_mode.store(mode, std::memory_order_relaxed);
}

// k == 0 -> notify_all(), otherwise notify_n(k) with 1 <= k < NT
void commit_phase(uint64_t g, size_t k) {

  reset_phase(MODE_COMMIT);
  g_gen.store(g, std::memory_order_release);

  // 1. force every thread into the committed waiter state
  if(!wait_for([]{ return g_prepared.load(std::memory_order_acquire) == NT; },
               milliseconds(3000))) {
    std::snprintf(g_msg, sizeof(g_msg),
      "only %zu of %zu threads reached prepare_wait within 3s",
      g_prepared.load(std::memory_order_acquire), NT);
    fail(g_msg);
  }

  // give the waiters time to actually block inside commit_wait
  std::this_thread::sleep_for(milliseconds(10));

  if(g_woken.load(std::memory_order_acquire) != 0) {
    std::snprintf(g_msg, sizeof(g_msg),
      "%zu waiter(s) returned from commit_wait before any notification was "
      "issued (premature wakeup)", g_woken.load(std::memory_order_acquire));
    fail(g_msg);
  }

  if(NOTIFIER->num_waiters() != NT) {
    std::snprintf(g_msg, sizeof(g_msg),
      "num_waiters()=%zu while %zu threads are committed waiters",
      NOTIFIER->num_waiters(), NT);
    fail(g_msg);
  }

  // 2. predicate first, then notify (as documented)
  g_pred.store(g, std::memory_order_seq_cst);

  size_t least;
  if(k == 0) { least = NT; NOTIFIER->notify_all(); }
  else       { least = k;  NOTIFIER->notify_n(k);  }

  if(!wait_for([least]{ return g_woken.load(std::memory_order_acquire) >= least; },
               milliseconds(3000))) {
    std::snprintf(g_msg, sizeof(g_msg),
      "lost wakeup: only %zu of %zu committed waiters woke up 3s after "
      "%s (num_waiters=%zu)",
      g_woken.load(std::memory_order_acquire), least,
      (k == 0 ? "notify_all()" : "notify_n()"), NOTIFIER->num_waiters());
    fail(g_msg);
  }

  if(k != 0) {
    NOTIFIER->notify_all();
    if(!wait_for([]{ return g_woken.load(std::memory_order_acquire) == NT; },
                 milliseconds(3000))) {
      std::snprintf(g_msg, sizeof(g_msg),
        "lost wakeup: only %zu of %zu waiters woke up 3s after the final "
        "notify_all() (num_waiters=%zu)",
        g_woken.load(std::memory_order_acquire), NT, NOTIFIER->num_waiters());
      fail(g_msg);
    }
  }

  if(!wait_for([]{ return g_done.load(std::memory_order_acquire) == NT; },
               milliseconds(3000))) {
    std::snprintf(g_msg, sizeof(g_msg),
      "only %zu of %zu threads completed the commit phase within 3s",
      g_done.load(std::memory_order_acquire), NT);
    fail(g_msg);
  }

  // 3. exactly the expected number of wakeups
  const size_t w = g_woken.load(std::memory_order_acquire);
  if(w != NT) {
    std::snprintf(g_msg, sizeof(g_msg),
      "expected exactly %zu wakeups, observed %zu", NT, w);
    fail(g_msg);
  }

  if(NOTIFIER->num_waiters() != 0) {
    std::snprintf(g_msg, sizeof(g_msg),
      "waiter count not restored to zero after all waiters woke up "
      "(num_waiters=%zu)", NOTIFIER->num_waiters());
    fail(g_msg);
  }
}

void race_phase(uint64_t g, uint64_t& seed) {

  reset_phase(MODE_RACE);
  g_gen.store(g, std::memory_order_release);

  if(!wait_for([]{ return g_ready.load(std::memory_order_acquire) == NT; },
               milliseconds(3000))) {
    std::snprintf(g_msg, sizeof(g_msg),
      "only %zu of %zu threads reached the race barrier within 3s",
      g_ready.load(std::memory_order_acquire), NT);
    fail(g_msg);
  }

  g_start.store(true, std::memory_order_release);

  unsigned d = static_cast<unsigned>(xs(seed) & 255u);
  while(d--) cpu_relax();

  g_pred.store(g, std::memory_order_seq_cst);   // predicate = true
  NOTIFIER->notify_all();                       // single notification

  if(!wait_for([]{ return g_done.load(std::memory_order_acquire) == NT; },
               milliseconds(3000))) {
    std::snprintf(g_msg, sizeof(g_msg),
      "lost wakeup: %zu of %zu threads still stuck in commit_wait 3s after "
      "the predicate was set and notify_all() was called (num_waiters=%zu)",
      NT - g_done.load(std::memory_order_acquire), NT, NOTIFIER->num_waiters());
    fail(g_msg);
  }

  if(NOTIFIER->num_waiters() != 0) {
    std::snprintf(g_msg, sizeof(g_msg),
      "waiter count not restored to zero after the race phase "
      "(num_waiters=%zu)", NOTIFIER->num_waiters());
    fail(g_msg);
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  NT = static_cast<size_t>(std::min<unsigned>(std::max<unsigned>(hw, 4u), 8u));

  NOTIFIER = new tf::AtomicNotifier(NT);   // intentionally never deleted

  std::vector<std::thread> threads;
  threads.reserve(NT);
  for(size_t i=0; i<NT; ++i) {
    threads.emplace_back(worker, i);
  }

  const auto t0     = clk::now();
  const auto budget = std::chrono::seconds(14);

  uint64_t gen  = 0;
  uint64_t seed = 0xDEADBEEFCAFEBABEull;
  int      round = 0;
  const int MAX_ROUNDS = 400;

  while(round < MAX_ROUNDS && (clk::now() - t0) < budget) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    // (A) all waiters committed, notify_all -> exactly NT wakeups
    commit_phase(++gen, 0);

    // (B) all waiters committed, notify_n(k) then notify_all
    const size_t k = (NT >= 2)
                   ? (1 + static_cast<size_t>(round) % (NT - 1))
                   : 1;
    commit_phase(++gen, k);

    // (C) racy trials: predicate store races with prepare_wait
    for(int t=0; t<64 && (clk::now() - t0) < budget; ++t) {
      race_phase(++gen, seed);
    }
  }

  g_stop.store(true, std::memory_order_release);
  g_gen.fetch_add(1, std::memory_order_release);

  for(auto& th : threads) {
    th.join();
  }

  if(NOTIFIER->num_waiters() != 0) {
    std::snprintf(g_msg, sizeof(g_msg),
      "waiter count leaked at shutdown (num_waiters=%zu)",
      NOTIFIER->num_waiters());
    fail(g_msg);
  }

  std::fprintf(stderr, "no bug found (%d rounds, %zu threads)\n", round, NT);
  return 0;
}

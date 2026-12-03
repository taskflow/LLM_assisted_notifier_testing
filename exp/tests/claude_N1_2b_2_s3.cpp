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
//
// Dekker pattern under test:
//   waiter  : prepare_wait()  [state += PREWAITER_INC ; fence]  -> load pred
//   notifier: store pred                                        -> notify_all()
// If the fence in prepare_wait() is not seq_cst, both sides can miss each
// other: the waiter commits and parks forever although the predicate is set.
// ---------------------------------------------------------------------------

namespace {

using clock_type = std::chrono::steady_clock;

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  __asm__ __volatile__("" ::: "memory");
#endif
}

// ---- tunables -------------------------------------------------------------
constexpr int    CYCLES_PER_ROUND = 256;    // wait/notify cycles per printed ROUND
constexpr int    MAX_ROUNDS       = 100000000;
constexpr double RUN_SECONDS      = 12.0;   // stress budget
constexpr double BARRIER_TIMEOUT  = 4.0;    // "a waiter did not come back"
constexpr double RECOVER_SECONDS  = 4.0;    // rescue attempt after a timeout
constexpr double SHUTDOWN_SECONDS = 4.0;
constexpr unsigned JITTER_MASK    = 31u;    // 0..31 relax slots of jitter

// ---- shared state ---------------------------------------------------------
std::atomic<unsigned> g_bar_count{0};
std::atomic<unsigned> g_bar_gen{0};
std::atomic<bool>     g_stop{false};
std::atomic<uint64_t> g_pred{0};            // the user predicate (relaxed on purpose)
std::atomic<unsigned> g_exited{0};
unsigned              g_parts = 0;          // barrier participants (waiters + main)

tf::NonblockingNotifier* g_nb = nullptr;    // never deleted (avoids dtor assert on exit)

// sense-free generation barrier; waiters can bail out when g_stop is set
bool barrier_worker() {
  unsigned g = g_bar_gen.load(std::memory_order_acquire);
  if(g_bar_count.fetch_add(1, std::memory_order_acq_rel) + 1 == g_parts) {
    g_bar_count.store(0, std::memory_order_relaxed);
    g_bar_gen.store(g + 1, std::memory_order_release);
    return true;
  }
  unsigned spins = 0;
  while(g_bar_gen.load(std::memory_order_acquire) == g) {
    if(g_stop.load(std::memory_order_relaxed)) return false;
    cpu_relax();
    if((++spins & 0x3FFu) == 0) std::this_thread::yield();
  }
  return true;
}

// main's barrier: same protocol, but with a timeout so a stuck waiter is caught
bool barrier_main(unsigned& g_out, double timeout_s) {
  unsigned g = g_bar_gen.load(std::memory_order_acquire);
  g_out = g;
  if(g_bar_count.fetch_add(1, std::memory_order_acq_rel) + 1 == g_parts) {
    g_bar_count.store(0, std::memory_order_relaxed);
    g_bar_gen.store(g + 1, std::memory_order_release);
    return true;
  }
  auto t0 = clock_type::now();
  unsigned spins = 0;
  while(g_bar_gen.load(std::memory_order_acquire) == g) {
    cpu_relax();
    if((++spins & 0x3FFu) == 0) {
      std::this_thread::yield();
      if(std::chrono::duration<double>(clock_type::now() - t0).count() > timeout_s) {
        return false;
      }
    }
  }
  return true;
}

struct Stats {
  alignas(128) uint64_t waits   = 0;   // times the wait protocol was entered
  uint64_t commits = 0;                // times commit_wait() was called
};

std::vector<Stats>* g_stats = nullptr;

void waiter_fn(size_t tid) {
  uint64_t c   = 0;
  uint64_t rng = 0x9E3779B97F4A7C15ull * (tid + 1) + 0xDEADBEEFull;
  uint64_t waits = 0, commits = 0;

  for(;;) {
    if(!barrier_worker())                            break;
    if(g_stop.load(std::memory_order_relaxed))       break;
    ++c;

    // jitter: sweep the waiter across the notifier's store window
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    unsigned d = static_cast<unsigned>((rng >> 33) & JITTER_MASK);
    for(unsigned i = 0; i < d; ++i) cpu_relax();

    // ---- the two-phase wait protocol; nothing between prepare and recheck --
    while(g_pred.load(std::memory_order_relaxed) < c) {
      ++waits;
      g_nb->prepare_wait(tid);
      if(g_pred.load(std::memory_order_relaxed) >= c) {
        g_nb->cancel_wait(tid);
        break;
      }
      ++commits;
      g_nb->commit_wait(tid);   // <-- a lost wakeup parks us here forever
    }
    // -----------------------------------------------------------------------
  }

  (*g_stats)[tid].waits   = waits;
  (*g_stats)[tid].commits = commits;
  g_exited.fetch_add(1, std::memory_order_release);
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  unsigned NW = (hw > 2) ? (hw - 1) : 2;   // waiters; main thread is the notifier
  if(NW > 32) NW = 32;

  g_parts = NW + 1;
  g_nb    = new tf::NonblockingNotifier(NW);
  g_stats = new std::vector<Stats>(NW);

  std::fprintf(stderr, "waiters=%u notifier=1 cycles/round=%d\n", NW, CYCLES_PER_ROUND);

  std::vector<std::thread> threads;
  threads.reserve(NW);
  for(unsigned i = 0; i < NW; ++i) {
    threads.emplace_back(waiter_fn, i);
  }

  uint64_t c   = 0;
  uint64_t rng = 0x853C49E6748FEA9Bull;
  auto     t_start = clock_type::now();
  int      last_round = 0;

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    last_round = round;
    std::fprintf(stderr, "ROUND %d\n", round);

    for(int k = 0; k < CYCLES_PER_ROUND; ++k) {

      unsigned g = 0;
      if(!barrier_main(g, BARRIER_TIMEOUT)) {
        // Somebody never returned from the wait protocol. Try to rescue it:
        // the predicate has been true for seconds and notify_all() was already
        // issued, so if an extra notify_all() releases it, it was parked.
        auto t0 = clock_type::now();
        bool rescued = false;
        while(std::chrono::duration<double>(clock_type::now() - t0).count() < RECOVER_SECONDS) {
          g_nb->notify_all();
          if(g_bar_gen.load(std::memory_order_acquire) != g) { rescued = true; break; }
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if(rescued) {
          fail("lost wakeup: a waiter stayed parked in commit_wait() although the "
               "predicate was published before notify_all(); an extra notify_all() "
               "released it");
        }
        fail("stuck waiter: a thread never returned from the wait protocol even "
             "after repeated notify_all()");
      }

      ++c;

      // jitter on the notifier side too, so the relative offset varies
      rng = rng * 6364136223846793005ull + 1442695040888963407ull;
      unsigned d = static_cast<unsigned>((rng >> 33) & JITTER_MASK);
      for(unsigned i = 0; i < d; ++i) cpu_relax();

      // ---- publish predicate, then notify -----------------------------------
      g_pred.store(c, std::memory_order_relaxed);
      g_nb->notify_all();
      // -----------------------------------------------------------------------
    }

    if(std::chrono::duration<double>(clock_type::now() - t_start).count() > RUN_SECONDS) {
      break;
    }
  }

  // ---- shutdown (bounded: never hang) --------------------------------------
  g_stop.store(true, std::memory_order_relaxed);
  g_pred.store(~uint64_t(0), std::memory_order_relaxed);   // predicate always true now

  auto t0 = clock_type::now();
  while(g_exited.load(std::memory_order_acquire) != NW) {
    g_nb->notify_all();
    if(std::chrono::duration<double>(clock_type::now() - t0).count() > SHUTDOWN_SECONDS) {
      fail("lost wakeup at shutdown: waiter(s) never returned from commit_wait() "
           "although the predicate is permanently true and notify_all() was "
           "issued repeatedly");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  for(auto& t : threads) t.join();

  uint64_t waits = 0, commits = 0;
  for(unsigned i = 0; i < NW; ++i) { waits += (*g_stats)[i].waits; commits += (*g_stats)[i].commits; }
  std::fprintf(stderr,
    "no bug found: rounds=%d cycles=%llu wait-entries=%llu commit_wait=%llu\n",
    last_round, (unsigned long long)c,
    (unsigned long long)waits, (unsigned long long)commits);

  return 0;
}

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
// Structure of one round:
//   * N persistent worker threads are released into the round through a
//     round-counter barrier.
//   * Every worker calls prepare_wait(i), announces itself, and then blocks in
//     commit_wait(i).  The main thread does not notify before it has observed
//     that *all* N workers are registered (registered == N and
//     num_waiters() == N), i.e. all of them are committed waiters.
//   * The main thread publishes the predicate and issues exactly one
//     notification (notify_all / notify_n / notify_one depending on the mode)
//     and then waits, *without re-notifying*, for all workers to come back.
//     A missing wakeup therefore shows up as a timeout instead of a hang.
//   * Finally the number of wakeups is checked to be exactly N and the
//     internal waiter count is checked to be back to zero.
//
// Mode 3 additionally exercises the racy Dekker path (predicate is set while
// the workers are still registering); there every worker must still return
// exactly once, either through cancel_wait() or through commit_wait().
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::microseconds;

std::atomic<unsigned> g_round     {0};   // round number workers should run
std::atomic<unsigned> g_registered{0};   // workers that finished prepare_wait
std::atomic<unsigned> g_woke      {0};   // workers that finished waiting
std::atomic<int>      g_mode      {0};
std::atomic<int>      g_predicate {0};
std::atomic<bool>     g_quit      {false};

unsigned g_N = 8;                        // written before threads start

template <typename F>
bool poll_until(F f, milliseconds tmo) {
  const auto dl = clk::now() + tmo;
  unsigned spins = 0;
  while(!f()) {
    if(clk::now() > dl) {
      return f();
    }
    if(++spins < 512) std::this_thread::yield();
    else              std::this_thread::sleep_for(microseconds(100));
  }
  return true;
}

void worker(tf::AtomicNotifier* nf, size_t id) {
  unsigned r = 1;
  for(;;) {
    // ---- barrier: wait for the start of round r -----------------------
    for(;;) {
      if(g_quit.load(std::memory_order_acquire)) return;
      if(g_round.load(std::memory_order_acquire) == r) break;
      std::this_thread::yield();
    }

    const int mode = g_mode.load(std::memory_order_relaxed);

    nf->prepare_wait(id);
    g_registered.fetch_add(1, std::memory_order_release);

    if(mode == 3) {
      // full (racy) protocol: predicate may already be true
      if(g_predicate.load(std::memory_order_seq_cst)) {
        nf->cancel_wait(id);
      }
      else {
        nf->commit_wait(id);
      }
    }
    else {
      // the main thread only notifies after it has seen every worker
      // registered, so committing unconditionally is safe here and forces
      // all threads into the committed waiter state.
      nf->commit_wait(id);
    }

    g_woke.fetch_add(1, std::memory_order_release);
    ++r;
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  g_N = hw * 2;
  if(g_N < 4)  g_N = 4;
  if(g_N > 16) g_N = 16;

  tf::AtomicNotifier notifier(g_N);

  std::vector<std::thread> workers;
  workers.reserve(g_N);
  for(unsigned i=0; i<g_N; ++i) {
    workers.emplace_back(worker, &notifier, static_cast<size_t>(i));
  }

  const auto t0        = clk::now();
  const auto budget    = std::chrono::seconds(12);   // stop launching rounds
  const auto phase_tmo = milliseconds(2000);         // deadlock detection
  const unsigned ROUNDS = 400;

  for(unsigned r=1; r<=ROUNDS; ++r) {

    if(clk::now() - t0 > budget) break;   // keep the total runtime bounded

    std::fprintf(stderr, "ROUND %u\n", r);

    const int mode = static_cast<int>(r % 4);

    g_mode.store(mode, std::memory_order_relaxed);
    g_predicate.store(0, std::memory_order_relaxed);
    g_registered.store(0, std::memory_order_relaxed);
    g_woke.store(0, std::memory_order_relaxed);
    g_round.store(r, std::memory_order_release);     // release the workers

    if(mode != 3) {

      // (1) force every thread into the committed waiter state -----------
      if(!poll_until([]{ return g_registered.load(std::memory_order_acquire) == g_N; },
                     phase_tmo)) {
        fail("timeout while waiting for all threads to become waiters");
      }

      if(notifier.num_waiters() != g_N) {
        fail("num_waiters() does not match the number of committed waiters");
      }

      if(g_woke.load(std::memory_order_acquire) != 0) {
        fail("a thread returned from commit_wait() before any notification");
      }

      // half of the rounds give the waiters time to really block (deep
      // wakeup path), the other half hit the narrow pre-block race window
      if((r & 1u) == 0) {
        std::this_thread::sleep_for(microseconds(200));
        if(g_woke.load(std::memory_order_acquire) != 0) {
          fail("a thread returned from commit_wait() before any notification");
        }
      }

      // (2) publish predicate and notify exactly once --------------------
      g_predicate.store(1, std::memory_order_seq_cst);

      if(mode == 0) {
        notifier.notify_all();
        if(!poll_until([]{ return g_woke.load(std::memory_order_acquire) >= g_N; },
                       phase_tmo)) {
          fail("lost wakeup: notify_all() did not wake all committed waiters");
        }
      }
      else if(mode == 1) {
        notifier.notify_n(g_N);
        if(!poll_until([]{ return g_woke.load(std::memory_order_acquire) >= g_N; },
                       phase_tmo)) {
          fail("lost wakeup: notify_n(N) did not wake all committed waiters");
        }
      }
      else { // mode == 2, notify_one
        notifier.notify_one();
        bool got = poll_until([]{ return g_woke.load(std::memory_order_acquire) >= 1; },
                              milliseconds(300));
        for(int k=0; !got && k<3; ++k) {
          notifier.notify_one();
          got = poll_until([]{ return g_woke.load(std::memory_order_acquire) >= 1; },
                           milliseconds(300));
        }
        if(!got) {
          fail("lost wakeup: repeated notify_one() woke no committed waiter");
        }
        // notify_one() only promises one waiter; release the rest.
        const auto dl = clk::now() + phase_tmo;
        for(;;) {
          notifier.notify_all();
          if(poll_until([]{ return g_woke.load(std::memory_order_acquire) >= g_N; },
                        milliseconds(20))) {
            break;
          }
          if(clk::now() > dl) {
            fail("lost wakeup: waiters stuck despite repeated notify_all()");
          }
        }
      }
    }
    else {
      // (3) racy Dekker path: notify while the threads are registering
      g_predicate.store(1, std::memory_order_seq_cst);
      notifier.notify_all();
      if(!poll_until([]{ return g_woke.load(std::memory_order_acquire) >= g_N; },
                     phase_tmo)) {
        fail("lost wakeup: thread blocked although the predicate was set "
             "before notify_all()");
      }
    }

    // (4) exactly the expected number of wakeups ------------------------
    const unsigned woke = g_woke.load(std::memory_order_acquire);
    if(woke != g_N) {
      std::fprintf(stderr, "  woke=%u expected=%u\n", woke, g_N);
      fail("wrong number of wakeups (expected exactly N)");
    }
    if(notifier.num_waiters() != 0) {
      fail("waiter count did not drop back to zero after all threads woke up");
    }
  }

  g_quit.store(true, std::memory_order_release);
  for(auto& t : workers) t.join();

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

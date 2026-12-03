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
// Phase A ("committed waiter" phase):
//   * every worker calls prepare_wait() and then commit_wait() unconditionally
//   * the driver thread waits until num_waiters() == N (i.e. every worker has
//     published itself as a waiter) and then sleeps a little so that all of
//     them are really parked inside commit_wait()  -> requirement (1)
//   * only then a notification is issued (notify_all / notify_n / N x
//     notify_one)
//   * the driver waits with a timeout for exactly N wakeups -> requirements
//     (2) and (3).  A lost wakeup shows up as a timeout, a spurious wakeup
//     shows up as "woke != 0" before the notification.
//
// Phase B ("racy" phase):
//   * classic producer/consumer использование of the notifier where the
//     notification races with prepare_wait()/commit_wait().  A lost wakeup
//     manifests as tokens that are never consumed (detected with a timeout).
//
// The whole test is time bounded (< ~21s worst case).
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstddef>

namespace {

using clk = std::chrono::steady_clock;
using ms  = std::chrono::milliseconds;
using us  = std::chrono::microseconds;

std::atomic<unsigned> g_round{0};

void announce() {
  std::fprintf(stderr, "ROUND %u\n", g_round.fetch_add(1) + 1u);
}

// Spin (with backoff) until the predicate holds; returns false on timeout.
template <typename P>
bool spin_until(P p, ms timeout) {
  const auto t0 = clk::now();
  unsigned spins = 0;
  while(!p()) {
    if(clk::now() - t0 > timeout) return false;
    if(++spins < 1024) std::this_thread::yield();
    else               std::this_thread::sleep_for(us(200));
  }
  return true;
}

// ---------------------------------------------------------------------------
// Phase A: all threads are forced into the committed waiter state.
// ---------------------------------------------------------------------------
void phase_committed(size_t N, clk::time_point deadline) {

  tf::AtomicNotifier ec(N);

  std::atomic<unsigned> seq{0};      // round number published by the driver
  std::atomic<unsigned> woke{0};     // wakeups observed in the current round
  std::atomic<bool>     stop{false};

  auto worker = [&](size_t id) {
    for(unsigned my = 1; ; ++my) {
      unsigned spins = 0;
      while(seq.load(std::memory_order_acquire) != my) {
        if(stop.load(std::memory_order_acquire)) return;
        if(++spins < 2048) std::this_thread::yield();
        else               std::this_thread::sleep_for(us(50));
      }
      // Deliberately no predicate check: the driver guarantees that the
      // notification is issued only *after* every worker is a waiter, so a
      // correct notifier must always release us here.
      ec.prepare_wait(id);
      ec.commit_wait(id);
      woke.fetch_add(1, std::memory_order_acq_rel);
    }
  };

  std::vector<std::thread> ts;
  ts.reserve(N);
  for(size_t i = 0; i < N; ++i) ts.emplace_back(worker, i);

  const unsigned MAXR = 2000;
  const int naps[4] = {100, 300, 1000, 100};   // microseconds

  for(unsigned r = 1; r <= MAXR; ++r) {

    announce();

    woke.store(0, std::memory_order_relaxed);
    seq.store(r, std::memory_order_release);

    // (1) force every thread into the (committed) waiter state
    if(!spin_until([&]{ return ec.num_waiters() == N; }, ms(3000))) {
      std::fprintf(stderr, "  num_waiters=%zu expected=%zu\n",
                   ec.num_waiters(), N);
      fail("threads never became registered waiters (prepare_wait stalled)");
    }
    std::this_thread::sleep_for(us(naps[r & 3u]));   // let them park

    if(woke.load(std::memory_order_acquire) != 0) {
      fail("commit_wait returned before any notification was issued");
    }
    if(ec.num_waiters() != N) {
      fail("waiter count changed while all threads were committed waiters");
    }

    const size_t half = (N / 2) ? (N / 2) : 1;

    switch(r % 4u) {
      case 0:
        ec.notify_all();
        break;
      case 1:
        ec.notify_n(N);
        break;
      case 2:
        for(size_t k = 0; k < N; ++k) ec.notify_one();
        break;
      default:
        // partial notification: at least `half` waiters must be released
        ec.notify_n(half);
        if(!spin_until([&]{
             return static_cast<size_t>(woke.load(std::memory_order_acquire)) >= half;
           }, ms(3000))) {
          std::fprintf(stderr, "  notify_n(%zu): only %u waiters woke\n",
                       half, woke.load());
          fail("lost wakeup: notify_n(k) released fewer than k committed waiters");
        }
        ec.notify_all();
        break;
    }

    // (2)+(3) exactly N wakeups, detected with a timeout
    if(!spin_until([&]{ return woke.load(std::memory_order_acquire) == N; },
                   ms(3000))) {
      std::fprintf(stderr, "  only %u of %zu committed waiters woke up\n",
                   woke.load(), N);
      fail("lost wakeup: a committed waiter was never released by the notification");
    }
    if(!spin_until([&]{ return ec.num_waiters() == 0; }, ms(3000))) {
      std::fprintf(stderr, "  num_waiters=%zu\n", ec.num_waiters());
      fail("waiter count did not drop back to zero after all wakeups");
    }
    if(woke.load(std::memory_order_acquire) != N) {
      fail("unexpected number of wakeups (more threads woke than expected)");
    }

    if(clk::now() > deadline) break;
  }

  stop.store(true, std::memory_order_release);
  for(auto& t : ts) t.join();
}

// ---------------------------------------------------------------------------
// Phase B: notifications race against prepare_wait()/commit_wait().
// ---------------------------------------------------------------------------
void phase_racy(size_t N, clk::time_point deadline) {

  tf::AtomicNotifier ec(N);

  std::atomic<long>     tokens{0};
  std::atomic<long>     consumed{0};
  std::atomic<bool>     stop{false};
  std::atomic<unsigned> exited{0};

  auto try_take = [&]() -> bool {
    long v = tokens.load(std::memory_order_seq_cst);
    while(v > 0) {
      if(tokens.compare_exchange_weak(v, v - 1,
                                      std::memory_order_seq_cst,
                                      std::memory_order_seq_cst)) {
        return true;
      }
    }
    return false;
  };

  auto worker = [&](size_t id) {
    for(;;) {
      if(try_take()) {
        consumed.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      if(stop.load(std::memory_order_acquire)) break;

      ec.prepare_wait(id);
      if(try_take()) {
        ec.cancel_wait(id);
        consumed.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      if(stop.load(std::memory_order_acquire)) {
        ec.cancel_wait(id);
        break;
      }
      ec.commit_wait(id);
    }
    exited.fetch_add(1, std::memory_order_release);
  };

  std::vector<std::thread> ts;
  ts.reserve(N);
  for(size_t i = 0; i < N; ++i) ts.emplace_back(worker, i);

  const long     T     = 5000;   // tokens per round
  const unsigned MAXR  = 200;

  for(unsigned r = 1; r <= MAXR; ++r) {

    announce();

    const long base = consumed.load(std::memory_order_relaxed);

    for(long i = 0; i < T; ++i) {
      tokens.fetch_add(1, std::memory_order_seq_cst);   // predicate first
      ec.notify_one();                                  // then notify
    }

    if(!spin_until([&]{
         return consumed.load(std::memory_order_relaxed) - base == T;
       }, ms(3000))) {
      std::fprintf(stderr, "  consumed %ld of %ld tokens, %ld still pending\n",
                   consumed.load() - base, T, tokens.load());
      fail("lost wakeup: produced work was never consumed (waiters stuck in commit_wait)");
    }

    if(clk::now() > deadline) break;
  }

  stop.store(true, std::memory_order_release);
  for(int i = 0; i < 5000 && exited.load(std::memory_order_acquire) != N; ++i) {
    ec.notify_all();
    std::this_thread::sleep_for(us(200));
  }
  if(exited.load(std::memory_order_acquire) != N) {
    std::fprintf(stderr, "  %u of %zu threads exited\n", exited.load(), N);
    fail("lost wakeup: threads could not be released from commit_wait at shutdown");
  }

  for(auto& t : ts) t.join();
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;

  const size_t N = std::min<size_t>(16, std::max<size_t>(4, size_t(hc) * 2));

  const auto t0 = clk::now();

  std::fprintf(stderr, "threads = %zu\n", N);

  phase_committed(N, t0 + std::chrono::seconds(8));
  phase_racy(N, t0 + std::chrono::seconds(16));

  std::fprintf(stderr, "no bug found (%u rounds)\n", g_round.load());
  return 0;
}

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

namespace {

using Clock = std::chrono::steady_clock;

// short, non-elidable delay used to sweep the race window
inline void tiny_delay(unsigned n) {
  static thread_local volatile unsigned sink = 0;
  for(unsigned i = 0; i < n; ++i) { sink = sink + 1; }
}

struct Bench {
  explicit Bench(size_t n) : notifier(n), nworkers(n) {}
  tf::AtomicNotifier    notifier;
  size_t                nworkers;
  std::atomic<int>      tasks{0};      // the user predicate: pending work
  std::atomic<uint64_t> consumed{0};   // monotonic progress counter
  std::atomic<size_t>   finished{0};
  std::atomic<bool>     stop{false};
  std::atomic<int>      sleepers{0};   // diagnostics only
};

// exactly the usage pattern documented for the notifier
void worker_main(Bench* b, size_t id, bool jitter) {

  uint64_t rng = 0x9E3779B97F4A7C15ull * (uint64_t(id) + 1) + 0xDEADBEEFull;
  auto next = [&]() -> uint64_t {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
  };
  unsigned sweep = 0;

  for(;;) {

    // 1) drain all currently visible work
    int t = b->tasks.load(std::memory_order_acquire);
    while(t > 0) {
      if(b->tasks.compare_exchange_weak(t, t - 1,
             std::memory_order_acq_rel, std::memory_order_acquire)) {
        b->consumed.fetch_add(1, std::memory_order_release);
        t = b->tasks.load(std::memory_order_acquire);
      }
    }

    if(b->stop.load(std::memory_order_acquire)) break;

    // 2) no work: announce the intent to sleep, then re-check the predicate
    b->notifier.prepare_wait(id);
    if(b->tasks.load(std::memory_order_acquire) > 0 ||
       b->stop.load(std::memory_order_acquire)) {
      b->notifier.cancel_wait(id);
      continue;
    }

    // widen the window between the failed re-check / epoch snapshot and the
    // actual block, so a concurrent notify can land inside it
    if(jitter) {
      unsigned d = unsigned(next() & 31u) + (sweep++ & 15u);
      if(d) tiny_delay(d);
    }

    b->sleepers.fetch_add(1, std::memory_order_relaxed);
    b->notifier.commit_wait(id);
    b->sleepers.fetch_sub(1, std::memory_order_relaxed);
  }

  b->finished.fetch_add(1, std::memory_order_release);
}

// returns after the phase is over (or exits the process through fail())
void run_phase(size_t W, bool jitter, int& round,
               Clock::time_point global_deadline,
               Clock::time_point phase_deadline) {

  Bench b(W);
  std::vector<std::thread> ths;
  ths.reserve(W);
  for(size_t i = 0; i < W; ++i) {
    ths.emplace_back(worker_main, &b, i, jitter);
  }

  uint64_t rng = 0x243F6A8885A308D3ull ^ (uint64_t(W) * 0x100000001B3ull);
  auto next = [&]() -> uint64_t {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng;
  };

  const int ITERS_PER_ROUND = 500;
  uint64_t target = 0;
  unsigned sweep  = 0;

  while(Clock::now() < phase_deadline && Clock::now() < global_deadline) {

    ++round;
    std::fprintf(stderr, "ROUND %d (workers=%zu)\n", round, W);

    for(int it = 0; it < ITERS_PER_ROUND; ++it) {

      if((it & 127) == 127 && Clock::now() >= phase_deadline) break;

      // sweep the publish/notify time relative to the workers' wait sequence
      unsigned d = (sweep++ & 127u);
      if((next() & 3u) == 0u) d += unsigned(next() & 255u);
      if(d) tiny_delay(d);

      const int k = 1 + int(next() % W);
      target += uint64_t(k);

      // publish the predicate, then notify
      b.tasks.fetch_add(k, std::memory_order_release);

      switch(next() & 3u) {
        case 0:  b.notifier.notify_one();          break;
        case 1:  b.notifier.notify_n(size_t(k));   break;
        case 2:  b.notifier.notify_all();          break;
        default: b.notifier.notify_n(1);           break;
      }

      // internal sanity: at most one outstanding waiter slot per worker
      if(b.notifier.num_waiters() > W) {
        std::fprintf(stderr, "num_waiters=%zu workers=%zu\n",
                     b.notifier.num_waiters(), W);
        fail("internal waiter count exceeded the number of waiting threads");
      }

      // Wait for this batch to be consumed. We deliberately do NOT notify
      // again here: a lost wakeup must show up as a permanent stall.
      uint64_t last  = b.consumed.load(std::memory_order_acquire);
      auto t_prog    = Clock::now();
      unsigned spins = 0;
      while(last < target) {
        uint64_t c = b.consumed.load(std::memory_order_acquire);
        if(c != last) { last = c; t_prog = Clock::now(); spins = 0; continue; }
        if(++spins > 4000u) {
          spins = 0;
          if(Clock::now() - t_prog > std::chrono::milliseconds(5000)) {
            std::fprintf(stderr,
              "stall: round=%d iter=%d workers=%zu pending=%d consumed=%llu "
              "target=%llu sleepers=%d waiters=%zu\n",
              round, it, W, b.tasks.load(std::memory_order_relaxed),
              (unsigned long long)last, (unsigned long long)target,
              b.sleepers.load(std::memory_order_relaxed),
              b.notifier.num_waiters());
            fail("lost wakeup: work was published and notified, but no waiter "
                 "made any progress for 5 seconds");
          }
          std::this_thread::yield();
        }
      }
    }
  }

  // ---- shutdown: repeated notify_all must eventually wake every waiter ----
  b.stop.store(true, std::memory_order_release);
  auto t0 = Clock::now();
  while(b.finished.load(std::memory_order_acquire) < W) {
    b.notifier.notify_all();
    if(Clock::now() - t0 > std::chrono::milliseconds(3000)) {
      std::fprintf(stderr, "shutdown: finished=%zu of %zu, waiters=%zu\n",
                   b.finished.load(std::memory_order_relaxed), W,
                   b.notifier.num_waiters());
      fail("lost wakeup: waiters stayed blocked in commit_wait despite "
           "repeated notify_all");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  for(auto& t : ths) t.join();
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;

  std::vector<size_t> counts;
  auto add = [&](size_t w) {
    if(w == 0) return;
    for(auto c : counts) if(c == w) return;
    counts.push_back(w);
  };
  add(1);                                     // tightest 1:1 ping-pong
  add(2);                                     // two hammering waiters
  add(hc);                                    // saturate all cores
  add(std::min<size_t>(size_t(hc) * 2, 16));  // oversubscribed -> preemption

  const auto start           = Clock::now();
  const auto global_deadline = start + std::chrono::milliseconds(16000);
  const auto slice = std::chrono::milliseconds(16000 / (long)counts.size());

  int round = 0;
  for(size_t i = 0; i < counts.size(); ++i) {
    if(Clock::now() >= global_deadline) break;
    auto phase_deadline = Clock::now() + slice;
    if(phase_deadline > global_deadline) phase_deadline = global_deadline;
    run_phase(counts[i], /*jitter=*/true, round, global_deadline, phase_deadline);
  }

  std::fprintf(stderr, "no bug found after %d rounds\n", round);
  return 0;
}

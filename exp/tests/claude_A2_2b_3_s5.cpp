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
// Test: target the prepare_wait -> commit_wait transition.
//
// Protocol per iteration (one waiter thread + one notifier thread per pair):
//
//   waiter                                  notifier
//   ------                                  --------
//   pred = 0
//   prepare_wait(0)
//   publish "prepared = i"           ---->  observe "prepared = i"
//   (short randomized gap)                  (randomized delay: 0 .. ~400us,
//   if(pred) cancel_wait(0)                  so the notify lands either inside
//   else     commit_wait(0)                  the window, or after the waiter
//                                            is already parked in commit_wait)
//                                           pred = 1
//                                           notify_one()/notify_all()
//
// A correct notifier guarantees the waiter always returns: either it sees the
// predicate before committing, or the notifier sees the registered waiter and
// bumps the epoch (waking it).  A waiter that never returns is a lost wakeup.
// ---------------------------------------------------------------------------

#include <memory>
#include <algorithm>
#include <cstdint>

using clk = std::chrono::steady_clock;

static inline void cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static inline void spin_cycles(unsigned n) {
  for(unsigned i=0; i<n; ++i) cpu_pause();
}

static constexpr uint32_t ITERS = 64;

struct alignas(128) Pair {
  tf::AtomicNotifier*   nf {nullptr};
  std::atomic<uint32_t> prepared  {0};   // waiter -> notifier
  std::atomic<uint32_t> notified  {0};   // notifier -> waiter
  std::atomic<uint32_t> completed {0};   // waiter  -> watchdog
  std::atomic<uint32_t> pred      {0};   // the user predicate
  size_t idx {0};
};

static void waiter_fn(Pair* p) {

  for(uint32_t i=1; i<=ITERS; ++i) {

    // start of iteration i: predicate is false, no notification is in flight
    p->pred.store(0, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    p->nf->prepare_wait(0);
    p->prepared.store(i, std::memory_order_release);

    // small, varying gap so the notifier's call may land anywhere between
    // prepare_wait and commit_wait
    spin_cycles(static_cast<unsigned>((i*13 + p->idx) % 24));

    if(p->pred.load(std::memory_order_acquire) != 0) {
      p->nf->cancel_wait(0);
    }
    else {
      p->nf->commit_wait(0);   // must return once the notifier fires
    }

    // this notifier has exactly one waiter slot, used only by this thread
    if(p->nf->num_waiters() != 0) {
      fail("waiter count is non-zero after cancel_wait/commit_wait returned "
           "(waiter accounting corrupted around the prepare/commit window)");
    }

    // we only ever return from commit_wait after the paired notifier set the
    // predicate and notified; give the store a bounded amount of time to
    // become visible before declaring an unmatched (bogus) wakeup.
    auto dl = clk::now() + std::chrono::milliseconds(500);
    while(p->pred.load(std::memory_order_acquire) == 0) {
      std::atomic_thread_fence(std::memory_order_seq_cst);
      if(p->pred.load(std::memory_order_seq_cst) != 0) break;
      if(clk::now() > dl) {
        fail("wait returned although no notification was ever issued for this "
             "iteration (predicate never became true)");
      }
      cpu_pause();
    }

    // make sure no notification of iteration i can leak into iteration i+1
    while(p->notified.load(std::memory_order_acquire) != i) cpu_pause();

    p->completed.store(i, std::memory_order_release);
  }
}

static void notifier_fn(Pair* p) {

  for(uint32_t i=1; i<=ITERS; ++i) {

    while(p->prepared.load(std::memory_order_acquire) != i) cpu_pause();

    // interleave the notification at different offsets inside the
    // prepare_wait -> commit_wait window
    switch((i + p->idx) % 8) {
      case 0:  break;                                                        // immediately
      case 1:  spin_cycles(64);    break;
      case 2:  spin_cycles(1024);  break;
      case 3:  spin_cycles(8192);  break;
      case 4:  std::this_thread::sleep_for(std::chrono::microseconds(20));  break;
      case 5:  std::this_thread::sleep_for(std::chrono::microseconds(60));  break;
      case 6:  std::this_thread::sleep_for(std::chrono::microseconds(150)); break;
      default: std::this_thread::sleep_for(std::chrono::microseconds(400)); break;
    }

    // the waiter published "prepared" after prepare_wait and cannot leave the
    // window before we notify, so it must be registered here
    if(p->nf->num_waiters() == 0) {
      fail("prepare_wait did not register the waiter "
           "(num_waiters()==0 while a waiter is inside the window)");
    }

    p->pred.store(1, std::memory_order_release);
    if((i % 11) == 0) p->nf->notify_all();
    else              p->nf->notify_one();

    p->notified.store(i, std::memory_order_release);
  }
}

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;

  const size_t P = std::max<size_t>(4, hw);        // concurrent waiter/notifier pairs
  const size_t L = std::max<size_t>(2, hw/2);      // background load (forces preemption)

  const auto t_begin      = clk::now();
  const auto stress_limit = std::chrono::milliseconds(16000);

  std::atomic<bool> stop_load{false};
  std::vector<std::thread> load;
  load.reserve(L);
  for(size_t i=0; i<L; ++i) {
    load.emplace_back([&stop_load]{
      while(!stop_load.load(std::memory_order_relaxed)) {
        spin_cycles(512);
        std::this_thread::yield();
      }
    });
  }

  uint64_t round = 0;

  while(clk::now() - t_begin < stress_limit) {

    ++round;
    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)round);

    std::vector<std::unique_ptr<Pair>> pairs;
    pairs.reserve(P);
    for(size_t i=0; i<P; ++i) {
      auto p = std::make_unique<Pair>();
      p->idx = i;
      p->nf  = new tf::AtomicNotifier(1);
      pairs.push_back(std::move(p));
    }

    std::vector<std::thread> ts;
    ts.reserve(2*P);
    for(size_t i=0; i<P; ++i) ts.emplace_back(waiter_fn,   pairs[i].get());
    for(size_t i=0; i<P; ++i) ts.emplace_back(notifier_fn, pairs[i].get());

    // watchdog: a stuck waiter never advances its completed counter
    uint64_t last_sum = 0;
    auto last_progress = clk::now();
    for(;;) {
      uint64_t sum = 0;
      for(auto& p : pairs) sum += p->completed.load(std::memory_order_acquire);
      if(sum == (uint64_t)P * ITERS) break;
      if(sum != last_sum) {
        last_sum = sum;
        last_progress = clk::now();
      }
      else if(clk::now() - last_progress > std::chrono::seconds(3)) {
        // do NOT join (that would hang); report and exit
        fail("a waiter never returned: the notification issued after "
             "prepare_wait was lost across the prepare_wait/commit_wait "
             "transition (blocked forever in commit_wait)");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    for(auto& t : ts) t.join();
    for(auto& p : pairs) { delete p->nf; p->nf = nullptr; }
  }

  stop_load.store(true, std::memory_order_relaxed);
  for(auto& t : load) t.join();

  std::fprintf(stderr, "no bug found after %llu rounds\n",
               (unsigned long long)round);
  return 0;
}

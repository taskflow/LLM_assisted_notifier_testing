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
#include <algorithm>
#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

clk::time_point g_t0;

inline double elapsed_s() {
  return std::chrono::duration<double>(clk::now() - g_t0).count();
}

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

// bounded wait: tight spin first (keeps the race window tight), then sleep
template <class Pred>
bool wait_for(Pred pred, double timeout_s) {
  const auto deadline = clk::now() + std::chrono::duration_cast<clk::duration>(
                                       std::chrono::duration<double>(timeout_s));
  for(unsigned n = 0; ; ++n) {
    if(pred()) return true;
    if(n < 512) {
      cpu_relax();
    }
    else {
      if(clk::now() > deadline) return false;
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
}

// ===========================================================================
// Phase A: deterministic placement of the notification inside the window
//          [ prepare_wait() , commit_wait() )
// ===========================================================================

struct alignas(64) AChan {
  std::atomic<long> seq      {-1};   // driver -> waiter : start iteration i
  std::atomic<long> prepared {-1};   // waiter -> driver : prepare_wait() done
  std::atomic<long> release  {-1};   // driver -> waiter : go into commit_wait()
  std::atomic<long> done     {-1};   // waiter -> driver : commit_wait() returned
  std::atomic<bool> quit     {false};
};

void a_waiter(tf::NonblockingNotifier* nf, AChan* c, size_t wid) {
  for(long i = 0; ; ++i) {
    for(unsigned n = 0; c->seq.load(std::memory_order_acquire) < i; ++n) {
      if(c->quit.load(std::memory_order_acquire)) return;
      if(n < 128)       cpu_relax();
      else if(n < 2048) std::this_thread::yield();
      else              std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    nf->prepare_wait(wid);
    c->prepared.store(i, std::memory_order_release);
    // stay in the pre-wait stage until the driver has issued the notification
    for(unsigned n = 0; c->release.load(std::memory_order_acquire) < i; ++n) {
      if(n < 4096) cpu_relax();
      else         std::this_thread::yield();
    }
    nf->commit_wait(wid);                       // must return: we were notified
    c->done.store(i, std::memory_order_release);
  }
}

void phase_A(tf::NonblockingNotifier* nf, int a1_iters, int a2_iters) {

  AChan ch[2];
  std::thread t0(a_waiter, nf, &ch[0], (size_t)0);
  std::thread t1(a_waiter, nf, &ch[1], (size_t)1);

  long i0 = 0, i1 = 0;

  // ---- A1: exactly one pre-waiter, notified while it is in the pre-wait stage
  for(int k = 0; k < a1_iters; ++k, ++i0) {
    ch[0].seq.store(i0, std::memory_order_release);
    if(!wait_for([&]{ return ch[0].prepared.load(std::memory_order_acquire) >= i0; }, 5.0)) {
      fail("phase A1: waiter never reached prepare_wait() (5s)");
    }
    switch(k & 3) {                       // cover every notify flavour
      case 0:  nf->notify_one();  break;
      case 1:  nf->notify_n(1);   break;
      case 2:  nf->notify_n(2);   break;
      default: nf->notify_all();  break;
    }
    ch[0].release.store(i0, std::memory_order_release);
    if(!wait_for([&]{ return ch[0].done.load(std::memory_order_acquire) >= i0; }, 3.0)) {
      fail("phase A1: commit_wait() never returned although the waiter's pre-wait "
           "ticket had already been consumed by a notify (lost wakeup / stuck waiter)");
    }
  }

  // ---- A2: two ordered pre-waiters; ticket 0 is notified, ticket 1 must park
  //          and then be woken from the waiter stack.
  for(int k = 0; k < a2_iters; ++k, ++i0, ++i1) {
    ch[0].seq.store(i0, std::memory_order_release);
    if(!wait_for([&]{ return ch[0].prepared.load(std::memory_order_acquire) >= i0; }, 5.0)) {
      fail("phase A2: waiter 0 never reached prepare_wait() (5s)");
    }
    ch[1].seq.store(i1, std::memory_order_release);
    if(!wait_for([&]{ return ch[1].prepared.load(std::memory_order_acquire) >= i1; }, 5.0)) {
      fail("phase A2: waiter 1 never reached prepare_wait() (5s)");
    }

    nf->notify_one();                     // consumes the oldest ticket (waiter 0)
    ch[0].release.store(i0, std::memory_order_release);
    ch[1].release.store(i1, std::memory_order_release);

    if(!wait_for([&]{ return ch[0].done.load(std::memory_order_acquire) >= i0; }, 3.0)) {
      fail("phase A2: the pre-waiter whose ticket was consumed is stuck in "
           "commit_wait() (lost wakeup)");
    }
    // waiter 1 is either still a pre-waiter or already parked on the stack;
    // in both cases a single notify_one() must release it.
    nf->notify_one();
    if(!wait_for([&]{ return ch[1].done.load(std::memory_order_acquire) >= i1; }, 3.0)) {
      fail("phase A2: committed waiter was not released by notify_one() (lost wakeup)");
    }
  }

  ch[0].quit.store(true, std::memory_order_release);
  ch[1].quit.store(true, std::memory_order_release);
  t0.join();
  t1.join();
}

// ===========================================================================
// Phase B: randomized producer / consumer stress (over-subscribed)
// ===========================================================================

struct BCtl {
  alignas(64) std::atomic<long> avail    {0};
  alignas(64) std::atomic<long> consumed {0};
  alignas(64) std::atomic<int>  exited   {0};
  alignas(64) std::atomic<bool> done     {false};
};

void b_worker(tf::NonblockingNotifier* nf, BCtl* c, size_t wid) {
  for(;;) {
    // try to claim an item
    long v = c->avail.load(std::memory_order_acquire);
    bool got = false;
    while(v > 0) {
      if(c->avail.compare_exchange_weak(v, v - 1, std::memory_order_acq_rel,
                                                  std::memory_order_acquire)) {
        got = true;
        break;
      }
    }
    if(got) {
      c->consumed.fetch_add(1, std::memory_order_release);
      continue;
    }
    // two-phase wait protocol
    nf->prepare_wait(wid);
    if(c->avail.load(std::memory_order_seq_cst) > 0) { nf->cancel_wait(wid); continue; }
    if(c->done.load(std::memory_order_seq_cst))      { nf->cancel_wait(wid); break;    }
    nf->commit_wait(wid);
  }
  c->exited.fetch_add(1, std::memory_order_release);
}

void b_producer(tf::NonblockingNotifier* nf, BCtl* c, long items, uint32_t seed) {
  uint32_t s = seed | 1u;
  for(long i = 0; i < items; ++i) {
    c->avail.fetch_add(1, std::memory_order_seq_cst);     // predicate first
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    switch(s & 7u) {
      case 5:  nf->notify_n(1);  break;
      case 6:  nf->notify_n(2);  break;   // over-notification is harmless
      case 7:  nf->notify_all(); break;
      default: nf->notify_one(); break;
    }
    // jitter so that consumers really drain the queue and enter the wait path
    const unsigned d = (s >> 3) & 63u;
    for(unsigned k = 0; k < d; ++k) cpu_relax();
    if(((s >> 9) & 255u) == 0) std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

void phase_B(tf::NonblockingNotifier* nf, unsigned NW, unsigned NP,
             long per_prod, uint32_t seed) {

  BCtl b;
  std::vector<std::thread> ws, ps;
  ws.reserve(NW); ps.reserve(NP);
  for(unsigned i = 0; i < NW; ++i) ws.emplace_back(b_worker, nf, &b, (size_t)i);
  for(unsigned i = 0; i < NP; ++i) {
    ps.emplace_back(b_producer, nf, &b, per_prod, seed * 7919u + i * 104729u + 1u);
  }

  const long total = (long)NP * per_prod;

  // watchdog: consumption must keep making progress
  long last = -1;
  auto last_change = clk::now();
  for(;;) {
    const long c = b.consumed.load(std::memory_order_acquire);
    if(c >= total) break;
    if(c != last) { last = c; last_change = clk::now(); }
    else if(clk::now() - last_change > std::chrono::seconds(4)) {
      fail("phase B: consumers stopped making progress while items were pending "
           "(a waiter missed its wakeup)");
    }
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }

  for(auto& t : ps) t.join();

  // shutdown: predicate then one notify_all() must retire every worker
  b.done.store(true, std::memory_order_seq_cst);
  nf->notify_all();
  if(!wait_for([&]{ return b.exited.load(std::memory_order_acquire) == (int)NW; }, 3.0)) {
    fail("phase B: some worker did not exit after the termination predicate was set "
         "and notify_all() was issued (lost wakeup / stuck in commit_wait)");
  }
  for(auto& t : ws) t.join();

  if(nf->num_waiters() != 0) {
    fail("phase B: waiters are still parked after every worker has exited");
  }
}

} // namespace

int main() {

  g_t0 = clk::now();

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;

  // deliberate over-subscription: more preemption inside the race window
  const unsigned NW = std::min(16u, std::max(4u, hc + hc / 2));
  const unsigned NP = std::min(4u,  std::max(2u, hc / 4));
  const long PER_PROD = 4000;
  const double BUDGET = 13.0;                 // worst case run < 19s

  for(long round = 1; elapsed_s() < BUDGET; ++round) {

    std::fprintf(stderr, "ROUND %ld\n", round);

    // intentionally leaked: exiting from fail() must never trip ~Notifier()
    tf::NonblockingNotifier* nf = new tf::NonblockingNotifier(NW);

    phase_A(nf, 24, 8);                                   // deterministic window
    phase_B(nf, NW, NP, PER_PROD, (uint32_t)round);       // randomized stress
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

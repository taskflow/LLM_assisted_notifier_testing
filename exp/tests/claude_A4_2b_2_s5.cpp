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

using clk = std::chrono::steady_clock;

std::atomic<bool> g_failing{false};

// only one thread actually terminates the process
[[noreturn]] void report(const char* why) {
  if(g_failing.exchange(true, std::memory_order_acq_rel)) {
    // another thread is already reporting; wait for it to exit the process
    for(int i = 0; i < 100; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
  }
  fail(why);
}

volatile unsigned g_sink = 0;

inline void spin(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    g_sink = g_sink + 1;   // volatile: not optimizable away
  }
}

struct Ctx {
  tf::AtomicNotifier* nf {nullptr};
  unsigned nconsumers    {0};
  unsigned work_spin     {0};
  alignas(64) std::atomic<int>      avail    {0};      // the user predicate
  alignas(64) std::atomic<bool>     stop     {false};  // termination predicate
  alignas(64) std::atomic<uint64_t> consumed {0};
};

// watchdog / progress bookkeeping
std::atomic<bool>     g_finished  {false};
std::atomic<uint64_t> g_heartbeat {0};

inline void beat() { g_heartbeat.fetch_add(1, std::memory_order_relaxed); }

void watchdog(clk::time_point start) {
  uint64_t last = g_heartbeat.load(std::memory_order_relaxed);
  auto last_change = clk::now();
  while(!g_finished.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const uint64_t h = g_heartbeat.load(std::memory_order_relaxed);
    const auto now = clk::now();
    if(h != last) {
      last = h;
      last_change = now;
    }
    else if(now - last_change > std::chrono::seconds(6)) {
      report("stall: no progress for 6s -- thread(s) parked in commit_wait "
             "although a notification was issued (lost wakeup)");
    }
    if(now - start > std::chrono::seconds(22)) {
      report("global timeout: test could not finish (hang / lost wakeup)");
    }
  }
}

// ---------------------------------------------------------------------------
// consumer: canonical prepare_wait / re-check / commit_wait protocol
// ---------------------------------------------------------------------------
void consumer(Ctx* c, size_t id) {
  tf::AtomicNotifier& nf = *c->nf;

  for(;;) {

    // fast path: try to grab an item
    int q = c->avail.load(std::memory_order_acquire);
    bool got = false;
    while(q > 0) {
      if(c->avail.compare_exchange_weak(q, q - 1,
             std::memory_order_acq_rel, std::memory_order_acquire)) {
        got = true;
        break;
      }
    }
    if(got) {
      c->consumed.fetch_add(1, std::memory_order_release);
      spin(c->work_spin);
      continue;
    }

    if(c->stop.load(std::memory_order_acquire)) {
      break;
    }

    // ---- park path: this is the race window we want to stress ----
    nf.prepare_wait(id);

    // a correct implementation must have exactly one registration per
    // waiting thread at this point
    if(nf.num_waiters() > c->nconsumers) {
      report("waiter count exceeds the number of threads that can wait: "
             "_state waiter field is not released (commit_wait never "
             "un-registers the waiter)");
    }

    // re-check the predicate after registering (Dekker's second half)
    if(c->avail.load(std::memory_order_seq_cst) > 0 ||
       c->stop.load(std::memory_order_seq_cst)) {
      nf.cancel_wait(id);
      continue;
    }

    nf.commit_wait(id);
  }
}

// ---------------------------------------------------------------------------
// producer: publish then notify, with a swept inter-item delay
// ---------------------------------------------------------------------------
void producer(Ctx* c, unsigned items, unsigned delay, unsigned mode) {
  tf::AtomicNotifier& nf = *c->nf;

  for(unsigned i = 0; i < items; ++i) {
    c->avail.fetch_add(1, std::memory_order_release);   // predicate = true
    switch(mode) {
      case 0:  nf.notify_one(); break;
      case 1:  if((i & 3u) == 3u) nf.notify_all(); else nf.notify_one(); break;
      default: nf.notify_n(1);  break;
    }
    if(nf.num_waiters() > c->nconsumers) {
      report("waiter count exceeds the number of threads that can wait: "
             "notify_* is gating on a corrupted waiter count");
    }
    spin(delay);
  }
}

} // namespace

// ---------------------------------------------------------------------------

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  unsigned nc = hc;                      // consumers
  if(nc < 2) nc = 2;
  if(nc > 8) nc = 8;
  const unsigned np = 2;                 // producers

  // delay sweep: covers "notify inside the registration window" up to
  // "notify while the waiter is genuinely parked in the kernel"
  static const unsigned kDelays[] = {
    0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96,
    128, 192, 256, 384, 512, 768, 1024, 2048
  };
  const unsigned kNumDelays = sizeof(kDelays) / sizeof(kDelays[0]);

  const int      kMaxRounds        = 400;
  const unsigned kItemsPerProducer = 1000;
  const auto     kBudget           = std::chrono::seconds(15);

  const auto start = clk::now();
  std::thread wd(watchdog, start);

  for(int r = 1; r <= kMaxRounds; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);
    beat();

    if(clk::now() - start > kBudget) {
      break;   // stay well inside the time limit
    }

    tf::AtomicNotifier nf(nc);

    Ctx c;
    c.nf         = &nf;
    c.nconsumers = nc;
    c.work_spin  = static_cast<unsigned>(r % 8);

    const unsigned delay = kDelays[(r * 7u) % kNumDelays];
    const uint64_t total = uint64_t(kItemsPerProducer) * np;

    std::vector<std::thread> cons;
    std::vector<std::thread> prod;
    cons.reserve(nc);
    prod.reserve(np);

    for(unsigned i = 0; i < nc; ++i) {
      cons.emplace_back(consumer, &c, size_t(i));
    }
    for(unsigned i = 0; i < np; ++i) {
      prod.emplace_back(producer, &c, kItemsPerProducer, delay,
                        unsigned((r + i) % 3));
    }

    for(auto& t : prod) t.join();
    beat();

    // every published item must eventually be consumed; if consumers are
    // sleeping on a notification that was lost, this never happens
    const auto drain_deadline = clk::now() + std::chrono::seconds(5);
    while(c.consumed.load(std::memory_order_acquire) < total) {
      if(clk::now() > drain_deadline) {
        report("timeout: items were published and notified but never "
               "consumed -- consumer(s) stuck in commit_wait (lost wakeup)");
      }
      beat();
      std::this_thread::yield();
    }
    beat();

    // terminate: set predicate, then a single notify_all (as the protocol
    // prescribes).  A correct notifier wakes every parked consumer here.
    c.stop.store(true, std::memory_order_seq_cst);
    nf.notify_all();

    for(auto& t : cons) t.join();   // a lost wakeup here => watchdog stall
    beat();

    if(c.consumed.load(std::memory_order_acquire) != total) {
      report("item accounting mismatch: consumed != produced");
    }
    if(c.avail.load(std::memory_order_acquire) != 0) {
      report("items left in the queue after all consumers exited");
    }

    // key invariant: no thread is inside prepare_wait..commit_wait anymore,
    // so the waiter field of _state must be exactly zero.
    const size_t nw = nf.num_waiters();
    if(nw != 0) {
      std::fprintf(stderr, "num_waiters() == %zu after all waiters returned "
                           "(expected 0)\n", nw);
      report("commit_wait returned without releasing the waiter count: "
             "_state waiter field leaks, so notify_* gates on a bogus count "
             "(spurious wakes now, epoch-field corruption / lost wakeups "
             "after 2^32 waits, and the destructor invariant is violated)");
    }
  }

  g_finished.store(true, std::memory_order_release);
  beat();
  wd.join();

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

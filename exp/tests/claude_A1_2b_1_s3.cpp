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
// Stress test for lost wakeups in tf::AtomicNotifier
// ---------------------------------------------------------------------------

#include <cstdarg>
#include <cstdint>
#include <algorithm>

namespace {

using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::microseconds;
using std::chrono::seconds;

char g_msg[512];

[[noreturn]] void failf(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::vsnprintf(g_msg, sizeof(g_msg), fmt, ap);
  va_end(ap);
  fail(g_msg);
}

// Cooperative back-off: yield for a while, then sleep, so that an
// oversubscribed machine still makes progress.
void relax(unsigned& spins) {
  if(++spins < 256) {
    std::this_thread::yield();
  }
  else {
    std::this_thread::sleep_for(microseconds(50));
    spins = 0;
  }
}

// Very short, non-yielding delay used to sweep the race window.
void tiny_delay(unsigned n) {
  volatile unsigned x = 0;
  for(unsigned i = 0; i < n; ++i) { x = x + 1; }
}

// Bounded wait -> false means "timed out" (i.e. deadlock / lost wakeup).
template <typename F>
bool wait_for(F f, milliseconds tmo) {
  const auto t0 = Clock::now();
  unsigned spins = 0;
  while(!f()) {
    if(Clock::now() - t0 > tmo) {
      return false;
    }
    relax(spins);
  }
  return true;
}

struct Ctx {

  tf::AtomicNotifier ec;
  const size_t N;

  // ---- phase A: every thread is forced into the committed waiter state ----
  std::atomic<uint64_t> a_go{0};        // round number released to workers
  std::atomic<size_t>   a_arrived{0};   // threads that finished prepare_wait
  std::atomic<size_t>   a_woke{0};      // threads that returned from commit_wait

  // ---- phase B: Dekker-style predicate race ----
  std::atomic<uint64_t> b_go{0};
  std::atomic<uint64_t> b_start{0};     // tight release barrier
  std::atomic<size_t>   b_ready{0};
  std::atomic<size_t>   b_done{0};
  std::atomic<int>      b_pred{0};      // the user predicate
  std::atomic<int>      b_bad{0};       // protocol left without seeing predicate

  std::atomic<bool>     stop{false};

  explicit Ctx(size_t n) : ec(n), N(n) {}
};

void worker(Ctx* c, size_t id) {

  for(uint64_t r = 1; ; ++r) {

    // ------------------------------------------------------------------
    // Phase A: register as a waiter, announce it, then commit (block).
    // ------------------------------------------------------------------
    {
      unsigned s = 0;
      while(c->a_go.load(std::memory_order_acquire) < r) {
        if(c->stop.load(std::memory_order_acquire)) return;
        relax(s);
      }
    }

    c->ec.prepare_wait(id);
    c->a_arrived.fetch_add(1, std::memory_order_seq_cst);
    c->ec.commit_wait(id);   // must not return before a notification arrives
    c->a_woke.fetch_add(1, std::memory_order_seq_cst);

    // ------------------------------------------------------------------
    // Phase B: canonical wait protocol racing against the notifier.
    // ------------------------------------------------------------------
    {
      unsigned s = 0;
      while(c->b_go.load(std::memory_order_acquire) < r) {
        if(c->stop.load(std::memory_order_acquire)) return;
        relax(s);
      }
    }

    c->b_ready.fetch_add(1, std::memory_order_seq_cst);

    // tight barrier: all workers start the protocol at (almost) the same
    // instant at which the main thread publishes the predicate
    while(c->b_start.load(std::memory_order_acquire) < r) {
      std::this_thread::yield();
    }

    bool ok = false;
    for(int k = 0; k < 32; ++k) {
      if(c->b_pred.load(std::memory_order_seq_cst)) { ok = true; break; }
      c->ec.prepare_wait(id);
      if(c->b_pred.load(std::memory_order_seq_cst)) {
        c->ec.cancel_wait(id);
        ok = true;
        break;
      }
      c->ec.commit_wait(id);   // a lost wakeup blocks here forever
    }
    if(!ok) {
      c->b_bad.store(1, std::memory_order_seq_cst);
    }

    c->b_done.fetch_add(1, std::memory_order_seq_cst);
  }
}

int run() {

  const unsigned hc = std::thread::hardware_concurrency();
  const size_t   N  = hc ? static_cast<size_t>(std::min(8u, std::max(4u, hc)))
                         : size_t(4);

  Ctx c(N);

  std::vector<std::thread> th;
  th.reserve(N);
  for(size_t i = 0; i < N; ++i) {
    th.emplace_back(worker, &c, i);
  }

  const auto     t_start    = Clock::now();
  const seconds  BUDGET(15);              // overall bound, well under 25s
  const milliseconds TMO(4000);           // per-wait deadlock timeout
  const uint64_t MAX_ROUNDS = 4000;

  for(uint64_t r = 1; r <= MAX_ROUNDS; ++r) {

    if(Clock::now() - t_start > BUDGET) {
      break;
    }

    std::fprintf(stderr, "ROUND %llu\n", static_cast<unsigned long long>(r));

    // =================== PHASE A =====================================
    // (1) force every thread into the committed waiter state
    c.a_arrived.store(0, std::memory_order_seq_cst);
    c.a_woke.store(0, std::memory_order_seq_cst);
    c.a_go.store(r, std::memory_order_seq_cst);

    if(!wait_for([&]{ return c.a_arrived.load(std::memory_order_seq_cst) == N; }, TMO)) {
      failf("phase A round %llu: only %zu/%zu threads completed prepare_wait "
            "within 4s (stuck before committing)",
            (unsigned long long)r, c.a_arrived.load(), N);
    }

    if(c.ec.num_waiters() != N) {
      failf("phase A round %llu: num_waiters()==%zu although %zu threads "
            "registered via prepare_wait",
            (unsigned long long)r, c.ec.num_waiters(), N);
    }

    // let every registered waiter actually park inside commit_wait
    std::this_thread::sleep_for(microseconds(800));

    // (3a) nobody may wake up before any notification is issued
    if(c.a_woke.load(std::memory_order_seq_cst) != 0) {
      failf("phase A round %llu: %zu thread(s) returned from commit_wait "
            "although no notification was issued",
            (unsigned long long)r, c.a_woke.load());
    }

    // one single notification event, alternating between the two wake paths
    const char* how;
    if(r & 1) {
      how = "notify_one x N";
      for(size_t k = 0; k < N; ++k) { c.ec.notify_one(); }
    }
    else {
      how = "notify_all";
      c.ec.notify_all();
    }

    // (2)+(3b) exactly N threads must come back, timeout means lost wakeup
    if(!wait_for([&]{ return c.a_woke.load(std::memory_order_seq_cst) == N; }, TMO)) {
      failf("phase A round %llu (%s): LOST WAKEUP -- only %zu of %zu committed "
            "waiters woke up within 4s",
            (unsigned long long)r, how, c.a_woke.load(), N);
    }

    if(c.a_woke.load(std::memory_order_seq_cst) != N) {
      failf("phase A round %llu (%s): %zu threads woke up but exactly %zu were "
            "expected", (unsigned long long)r, how, c.a_woke.load(), N);
    }

    if(!wait_for([&]{ return c.ec.num_waiters() == 0; }, milliseconds(1000))) {
      failf("phase A round %llu (%s): waiter count is %zu after all %zu waiters "
            "returned (corrupted waiter bookkeeping)",
            (unsigned long long)r, how, c.ec.num_waiters(), N);
    }

    // =================== PHASE B =====================================
    // canonical predicate protocol racing head-on with the notifier
    c.b_pred.store(0, std::memory_order_seq_cst);
    c.b_ready.store(0, std::memory_order_seq_cst);
    c.b_done.store(0, std::memory_order_seq_cst);
    c.b_bad.store(0, std::memory_order_seq_cst);
    c.b_go.store(r, std::memory_order_seq_cst);

    if(!wait_for([&]{ return c.b_ready.load(std::memory_order_seq_cst) == N; }, TMO)) {
      failf("phase B round %llu: only %zu/%zu threads reached the wait protocol "
            "within 4s", (unsigned long long)r, c.b_ready.load(), N);
    }

    c.b_start.store(r, std::memory_order_seq_cst);   // release all workers
    tiny_delay(static_cast<unsigned>((r * 37u) % 512u));  // sweep the window
    c.b_pred.store(1, std::memory_order_seq_cst);    // predicate = true
    c.ec.notify_all();                               // ... then notify

    if(!wait_for([&]{ return c.b_done.load(std::memory_order_seq_cst) == N; }, TMO)) {
      failf("phase B round %llu: LOST WAKEUP -- %zu of %zu threads finished, the "
            "rest are stuck in commit_wait although predicate=true and "
            "notify_all() was called",
            (unsigned long long)r, c.b_done.load(), N);
    }

    if(c.b_done.load(std::memory_order_seq_cst) != N) {
      failf("phase B round %llu: %zu threads finished but exactly %zu expected",
            (unsigned long long)r, c.b_done.load(), N);
    }

    if(c.b_bad.load(std::memory_order_seq_cst)) {
      failf("phase B round %llu: a thread left the wait protocol without ever "
            "observing the predicate (bogus epoch handling)",
            (unsigned long long)r);
    }

    if(!wait_for([&]{ return c.ec.num_waiters() == 0; }, milliseconds(1000))) {
      failf("phase B round %llu: waiter count is %zu after all threads finished "
            "the wait protocol", (unsigned long long)r, c.ec.num_waiters());
    }
  }

  // clean shutdown: workers are parked in their round barriers only
  c.stop.store(true, std::memory_order_seq_cst);
  for(auto& t : th) {
    t.join();
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

} // namespace

int main() {
  return run();
}

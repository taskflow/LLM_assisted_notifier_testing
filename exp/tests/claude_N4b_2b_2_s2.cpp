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
using std::chrono::milliseconds;
using std::chrono::microseconds;
using std::chrono::seconds;

// very short, non-optimizable delay
inline void tiny_delay(unsigned n) {
  for(volatile unsigned i = 0; i < n; ++i) { }
}

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};

// ---------------------------------------------------------------------------
// Probe 1: a waiter whose predicate is false MUST park inside commit_wait().
//
// Returns true only if (a) commit_wait() returned although nobody ever
// notified and the predicate stayed false, AND (b) a second waiter on the same
// notifier afterwards can neither park nor return -- i.e. the internal
// pre-waiter/epoch bookkeeping is broken.  Both conditions together cannot be
// produced by a (theoretically allowed) spurious atomic::wait() return.
// ---------------------------------------------------------------------------
bool probe_parking(unsigned observe_ms) {

  // intentionally leaked so that neither the notifier destructor's assertion
  // nor object destruction can interfere with reporting via fail()
  tf::NonblockingNotifier* nn = new tf::NonblockingNotifier(4);

  std::atomic<int> pred{0};
  std::atomic<int> ret1{0}, ret2{0}, fin1{0}, fin2{0}, started2{0};

  auto body = [&](size_t wid, std::atomic<int>* ret, std::atomic<int>* fin) {
    nn->prepare_wait(wid);
    if(pred.load(std::memory_order_seq_cst) != 0) {  // predicate became true
      nn->cancel_wait(wid);
      fin->store(1, std::memory_order_release);
      return;
    }
    nn->commit_wait(wid);                            // must block here
    ret->store(1, std::memory_order_release);
    fin->store(1, std::memory_order_release);
  };

  std::thread t1([&]{ body(0, &ret1, &fin1); });

  bool early = false;
  for(auto dl = clk::now() + milliseconds(observe_ms); clk::now() < dl; ) {
    if(ret1.load(std::memory_order_acquire)) { early = true; break; }
    std::this_thread::sleep_for(microseconds(200));
  }

  bool broken = false;
  std::thread t2;

  if(early) {
    // corroborate: is the notifier still able to park a waiter at all?
    t2 = std::thread([&]{
      started2.store(1, std::memory_order_release);
      body(1, &ret2, &fin2);
    });
    for(auto dl = clk::now() + seconds(2);
        clk::now() < dl && !started2.load(std::memory_order_acquire); ) {
      std::this_thread::sleep_for(microseconds(200));
    }
    if(started2.load(std::memory_order_acquire)) {
      broken = true;
      for(auto dl = clk::now() + milliseconds(300); clk::now() < dl; ) {
        if(ret2.load(std::memory_order_acquire) || nn->num_waiters() > 0) {
          broken = false;  // it parked or returned -> bookkeeping is fine
          break;
        }
        std::this_thread::sleep_for(microseconds(200));
      }
    }
  }

  // release everybody (bounded)
  pred.store(1, std::memory_order_seq_cst);
  auto dl = clk::now() + seconds(5);
  for(;;) {
    bool done = fin1.load(std::memory_order_acquire) &&
                (!t2.joinable() || fin2.load(std::memory_order_acquire));
    if(done) break;
    nn->notify_all();
    if(clk::now() > dl) {
      fail("waiter never returned from commit_wait() although the predicate was "
           "set and notify_all() was called repeatedly (lost wakeup)");
    }
    std::this_thread::sleep_for(microseconds(200));
  }

  t1.join();
  if(t2.joinable()) t2.join();

  return broken;
}

// ---------------------------------------------------------------------------
// Probe 2: producer/consumer stress on the prepare_wait -> commit_wait window.
// ---------------------------------------------------------------------------
struct Stress {
  tf::NonblockingNotifier*        nn{nullptr};
  std::atomic<long long>          items{0};
  std::atomic<unsigned long long> produced{0};
  std::atomic<unsigned long long> consumed{0};
  std::atomic<int>                stop{0};
  std::atomic<int>                alive{0};
};

void run_stress(unsigned round, unsigned hw) {

  const unsigned mode = round % 3;
  size_t C, P;
  if(mode == 0)      { C = 1;                            P = 1; }
  else if(mode == 1) { C = std::max<size_t>(2, hw / 2);  P = std::max<size_t>(1, hw / 4); }
  else               { C = std::max<size_t>(4, 2u * hw); P = std::max<size_t>(2, hw); }

  Stress s;
  s.nn = new tf::NonblockingNotifier(C);   // leaked on purpose (see above)
  s.alive.store((int)C, std::memory_order_relaxed);

  const unsigned jitter    = 1u + (round % 7);      // producer timing spread
  const unsigned wdelay    = (round % 5) * 40u;     // widen the race window
  const auto     phase_end = clk::now() + milliseconds(50);

  std::vector<std::thread> cons, prod;
  cons.reserve(C);
  prod.reserve(P);

  for(size_t i = 0; i < C; ++i) {
    cons.emplace_back([&s, i, wdelay]{
      for(;;) {
        // fast path: grab an item
        long long v = s.items.load(std::memory_order_seq_cst);
        bool got = false;
        while(v > 0) {
          if(s.items.compare_exchange_weak(v, v - 1,
                                           std::memory_order_seq_cst,
                                           std::memory_order_seq_cst)) {
            got = true;
            break;
          }
        }
        if(got) { s.consumed.fetch_add(1, std::memory_order_relaxed); continue; }

        if(s.stop.load(std::memory_order_seq_cst)) break;

        s.nn->prepare_wait(i);
        if(s.items.load(std::memory_order_seq_cst) > 0 ||
           s.stop.load(std::memory_order_seq_cst)) {
          s.nn->cancel_wait(i);
          continue;
        }
        tiny_delay(wdelay);   // maximize the chance a notify lands right here
        s.nn->commit_wait(i);
      }
      s.alive.fetch_sub(1, std::memory_order_release);
    });
  }

  for(size_t i = 0; i < P; ++i) {
    prod.emplace_back([&s, i, jitter, phase_end, round]{
      Rng rng(0x9E3779B97F4A7C15ull * (i + 1) + round * 1000003ull +
              (uint64_t)clk::now().time_since_epoch().count());
      while(clk::now() < phase_end) {
        for(int k = 0; k < 32; ++k) {
          uint64_t r  = rng.next();
          unsigned r4 = (unsigned)(r & 15);
          int batch = (r4 < 12) ? 1 : ((r4 < 15) ? 2 : 3);

          s.items.fetch_add(batch, std::memory_order_seq_cst);
          s.produced.fetch_add((unsigned)batch, std::memory_order_relaxed);

          if(batch == 1)      s.nn->notify_one();
          else if(batch == 2) s.nn->notify_n(2);
          else                s.nn->notify_all();

          uint64_t d = rng.next();
          if((d & 31) == 0) {
            std::this_thread::sleep_for(microseconds((d >> 8) % (20u * jitter + 1)));
          }
          else {
            tiny_delay((unsigned)((d >> 8) % (48u * jitter + 1)));
          }
        }
      }
    });
  }

  for(auto& t : prod) t.join();

  // ---- drain: a correct event-count can never leave work undrained ---------
  const unsigned long long target = s.produced.load(std::memory_order_relaxed);
  unsigned long long last_c = s.consumed.load(std::memory_order_relaxed);
  auto last_t = clk::now();
  for(;;) {
    unsigned long long c = s.consumed.load(std::memory_order_relaxed);
    if(c >= target) break;
    if(c != last_c) { last_c = c; last_t = clk::now(); }
    else if(clk::now() - last_t > seconds(3)) {
      fail("lost wakeup: consumers made no progress for 3s while queued work "
           "was still available and every push was followed by a notify");
    }
    std::this_thread::sleep_for(microseconds(200));
  }

  // ---- shutdown -----------------------------------------------------------
  s.stop.store(1, std::memory_order_seq_cst);
  auto dl = clk::now() + seconds(5);
  while(s.alive.load(std::memory_order_acquire) > 0) {
    s.nn->notify_all();
    if(clk::now() > dl) {
      fail("lost wakeup: consumers stayed blocked after the stop flag was set "
           "and notify_all() was called repeatedly");
    }
    std::this_thread::sleep_for(microseconds(100));
  }

  for(auto& t : cons) t.join();
}

} // namespace

// ---------------------------------------------------------------------------

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0)  hw = 4;
  if(hw > 16)  hw = 16;   // keep thread churn per round bounded

  const auto t0     = clk::now();
  const auto budget = seconds(18);   // hard bound, well below the 25s limit

  for(unsigned round = 1; ; ++round) {

    if(clk::now() - t0 >= budget) break;

    std::fprintf(stderr, "ROUND %u\n", round);
    std::fflush(stderr);

    if(probe_parking(40)) {
      fail("commit_wait() returned without any notification and the notifier is "
           "afterwards unable to park a waiter: the waiter never entered the "
           "wait set and the pre-waiter/epoch accounting is corrupted "
           "(wakeups can be lost)");
    }

    run_stress(round, hw);
  }

  return 0;
}

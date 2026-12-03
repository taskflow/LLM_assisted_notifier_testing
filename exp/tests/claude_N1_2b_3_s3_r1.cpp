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

#include <cstdint>

namespace {

using clk = std::chrono::steady_clock;

constexpr size_t EC_SIZE         = 4;      // notifier capacity
constexpr int    NWORKERS        = 4;      // phase-B waiters (wid 0..3)
constexpr int    NPRODUCERS      = 2;      // phase-B notifiers
constexpr int    PHASE_A_TRIALS  = 30000;
constexpr int    PHASE_B_ITEMS   = 1500;
constexpr int    MAX_ROUNDS      = 1000000;
constexpr auto   TIME_BUDGET     = std::chrono::milliseconds(15000);
constexpr auto   A_TIMEOUT       = std::chrono::milliseconds(2500);
constexpr auto   B_TIMEOUT       = std::chrono::milliseconds(2500);
constexpr auto   A_SLICE         = std::chrono::milliseconds(150);

inline void relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  __asm__ __volatile__("" ::: "memory");
#endif
}

// ~1 cycle per iteration: lets us sweep the alignment window finely.
inline void fine_delay(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
    __asm__ __volatile__("" ::: "memory");
  }
}

inline uint32_t xs(uint32_t& s) {
  s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s;
}

template <typename T>
struct alignas(64) Padded {
  std::atomic<T> v;
  char pad[64 - sizeof(std::atomic<T>)];
  Padded() : v(T{}) {}
};

// ---------------------------------------------------------------------------
// Phase A: tight store-buffer (Dekker) probe of the prepare_wait window.
//
//   waiter                                  notifier (main)
//   ------                                  ---------------
//   ack = t                                 (spin until ack == t)
//   fine_delay(wd)                          fine_delay(nd)
//   prepare_wait(0)        <<<< collide >>>> pred.store(1, relaxed)
//   if(pred relaxed) cancel                 notify_one()/notify_n(1)/notify_all()
//   else commit_wait(0)
//
// The waiter adds NO ordering of its own between prepare_wait() and the
// predicate load, and exactly ONE notification is issued per trial, so a
// swallowed wake-up leaves the waiter parked forever -> detected.
// ---------------------------------------------------------------------------
struct SBState {
  Padded<uint64_t> seq;      // trial id, published by main
  Padded<uint64_t> ack;      // waiter reached the launch point
  Padded<uint64_t> done;     // waiter finished the trial
  Padded<int>      pred;     // user-level predicate
  Padded<int>      quit;
  Padded<uint64_t> wdelay;
  Padded<uint64_t> parked;   // stats
  Padded<uint64_t> canceled; // stats
};

void sb_waiter(SBState* S, tf::NonblockingNotifier* ec, uint64_t start) {
  uint64_t last = start;
  uint64_t nparked = 0, ncancel = 0;
  for(;;) {
    uint64_t t;
    bool run = true;
    for(;;) {
      t = S->seq.v.load(std::memory_order_acquire);
      if(t != last) break;
      if(S->quit.v.load(std::memory_order_relaxed)) { run = false; break; }
      relax();
    }
    if(!run) break;
    last = t;

    const unsigned d = (unsigned)S->wdelay.v.load(std::memory_order_relaxed);
    S->ack.v.store(t, std::memory_order_release);
    fine_delay(d);

    // ---------------- critical window: no extra fences here ----------------
    ec->prepare_wait(0);
    if(S->pred.v.load(std::memory_order_relaxed) != 0) {
      ec->cancel_wait(0);
      ++ncancel;
    }
    else {
      ec->commit_wait(0);     // must not swallow the concurrent notification
      ++nparked;
    }
    // -----------------------------------------------------------------------

    S->done.v.store(t, std::memory_order_release);
  }
  S->parked.v.fetch_add(nparked, std::memory_order_relaxed);
  S->canceled.v.fetch_add(ncancel, std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Phase B: asynchronous, exact-count notification stress.
// Every published item is matched by exactly as many wake-ups as items, so no
// notification is redundant: losing one parks a worker while work is pending.
// ---------------------------------------------------------------------------
struct BState {
  tf::NonblockingNotifier* ec = nullptr;
  Padded<long long> items;
  Padded<long long> consumed;
  Padded<int>       flush;
  Padded<int>       wdone;
  Padded<int>       pdone;
};

bool try_take(BState* B) {
  long long v = B->items.v.load(std::memory_order_seq_cst);
  while(v > 0) {
    if(B->items.v.compare_exchange_weak(v, v - 1,
         std::memory_order_seq_cst, std::memory_order_seq_cst)) {
      return true;
    }
  }
  return false;
}

void bworker(BState* B, size_t wid, uint32_t seed) {
  uint32_t rng = seed | 1u;
  for(;;) {
    if(try_take(B)) {
      B->consumed.v.fetch_add(1, std::memory_order_relaxed);
      fine_delay(xs(rng) & 63u);
      continue;
    }
    if(B->flush.v.load(std::memory_order_seq_cst)) break;

    B->ec->prepare_wait(wid);

    if(try_take(B)) {                      // exercises the cancel path a lot
      B->ec->cancel_wait(wid);
      B->consumed.v.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    if(B->flush.v.load(std::memory_order_seq_cst)) {
      B->ec->cancel_wait(wid);
      break;
    }
    fine_delay(xs(rng) & 127u);            // randomize the prewait window
    B->ec->commit_wait(wid);
  }
  B->wdone.v.fetch_add(1, std::memory_order_release);
}

void bproducer(BState* B, int quota, uint32_t seed) {
  uint32_t rng = seed | 1u;
  while(quota > 0) {
    uint32_t r = xs(rng);
    int burst = 1 + (int)(r % 3u);
    if(burst > quota) burst = quota;
    quota -= burst;

    fine_delay((r >> 8) & 255u);

    B->items.v.fetch_add(burst, std::memory_order_seq_cst);   // publish first

    switch((r >> 16) % 8u) {
      case 0: case 1: case 2:
        for(int i = 0; i < burst; ++i) B->ec->notify_one();
        break;
      case 3: case 4: case 5:
        B->ec->notify_n((size_t)burst);
        break;
      case 6:
        if(burst > 1) { B->ec->notify_n((size_t)(burst - 1)); B->ec->notify_one(); }
        else          { B->ec->notify_one(); }
        break;
      default:
        B->ec->notify_all();
        break;
    }
    fine_delay((r >> 24) & 127u);
  }
  B->pdone.v.fetch_add(1, std::memory_order_release);
}

template <typename F>
void wait_for(F&& ready, std::chrono::milliseconds tmo, const char* msg) {
  int spins = 0;
  bool armed = false;
  clk::time_point dl;
  while(!ready()) {
    if(((++spins) & 511) == 0) {
      if(!armed) { dl = clk::now() + tmo; armed = true; }
      else if(clk::now() > dl) { fail(msg); }
    }
    relax();
  }
}

} // namespace

int main() {

  // heap allocated and intentionally leaked on the failure path: fail()/exit()
  // must not tear down the notifier while a thread is parked inside it.
  auto* ec = new tf::NonblockingNotifier(EC_SIZE);
  auto* S  = new SBState();
  auto* B  = new BState();
  B->ec = ec;

  const auto t0 = clk::now();
  uint64_t seq = 0;
  uint32_t rng = 0x9e3779b9u;
  int round = 0;

  for(round = 1; round <= MAX_ROUNDS; ++round) {

    std::fprintf(stderr, "ROUND %d\n", round);

    // ------------------------------------------------------------------
    // phase A - store-buffer probe of the prepare_wait -> commit_wait window
    // ------------------------------------------------------------------
    S->quit.v.store(0, std::memory_order_relaxed);
    S->pred.v.store(0, std::memory_order_relaxed);
    S->ack.v.store(seq, std::memory_order_relaxed);
    S->done.v.store(seq, std::memory_order_relaxed);

    std::thread wt(sb_waiter, S, ec, seq);

    const auto a0 = clk::now();
    for(int i = 0; i < PHASE_A_TRIALS; ++i) {

      uint32_t r = xs(rng);
      // sweep the relative alignment of the two critical accesses:
      // the waiter must out-wait the inter-core latency of the ack, so its
      // delay range is the wide one.
      const unsigned wd = (unsigned)((i & 511) + (r & 15u));
      const unsigned nd = (unsigned)(((i >> 9) & 31) + ((r >> 8) & 7u));

      const uint64_t t = ++seq;

      S->pred.v.store(0, std::memory_order_relaxed);
      S->wdelay.v.store(wd, std::memory_order_relaxed);
      S->seq.v.store(t, std::memory_order_release);

      // rendezvous BEFORE prepare_wait (this is the crucial difference)
      wait_for([&]{ return S->ack.v.load(std::memory_order_acquire) == t; },
               A_TIMEOUT,
               "phase A: the waiter never reached the trial launch point");

      fine_delay(nd);

      // publish the predicate, then notify exactly once
      S->pred.v.store(1, std::memory_order_relaxed);
      switch(i % 3) {
        case 0:  ec->notify_one();  break;
        case 1:  ec->notify_n(1);   break;
        default: ec->notify_all();  break;
      }

      wait_for([&]{ return S->done.v.load(std::memory_order_acquire) == t; },
               A_TIMEOUT,
               "lost wake-up: a notification issued concurrently with "
               "prepare_wait() did not release the waiter (still parked in "
               "commit_wait)");

      if((i & 255) == 0 && ec->num_waiters() != 0) {
        fail("phase A: a waiter is still registered as parked after "
             "commit_wait returned");
      }

      if((i & 1023) == 1023 && clk::now() - a0 > A_SLICE) break;
    }

    S->quit.v.store(1, std::memory_order_release);
    wt.join();

    if(ec->num_waiters() != 0) {
      fail("phase A: waiters still registered after the waiter thread exited");
    }

    // ------------------------------------------------------------------
    // phase B - asynchronous exact-count notification stress
    // ------------------------------------------------------------------
    B->items.v.store(0, std::memory_order_relaxed);
    B->consumed.v.store(0, std::memory_order_relaxed);
    B->flush.v.store(0, std::memory_order_relaxed);
    B->wdone.v.store(0, std::memory_order_relaxed);
    B->pdone.v.store(0, std::memory_order_relaxed);

    const int per   = PHASE_B_ITEMS / NPRODUCERS;
    const int total = per * NPRODUCERS;

    std::vector<std::thread> th;
    th.reserve(NWORKERS + NPRODUCERS);
    for(int w = 0; w < NWORKERS; ++w) {
      th.emplace_back(bworker, B, (size_t)w, xs(rng));
    }
    for(int p = 0; p < NPRODUCERS; ++p) {
      th.emplace_back(bproducer, B, per, xs(rng));
    }

    {
      long long last = -1;
      auto dl = clk::now() + B_TIMEOUT;
      for(;;) {
        const long long c = B->consumed.v.load(std::memory_order_acquire);
        if(c >= total) break;
        if(c != last) { last = c; dl = clk::now() + B_TIMEOUT; }   // progress
        else if(clk::now() > dl) {
          if(B->pdone.v.load(std::memory_order_acquire) < NPRODUCERS) {
            fail("phase B: a producer is stuck inside a notify operation");
          }
          fail("lost wake-up: published work items were never consumed "
               "(all waiters parked although work was available)");
        }
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    }

    B->flush.v.store(1, std::memory_order_seq_cst);
    {
      int last = -1;
      auto dl = clk::now() + B_TIMEOUT;
      for(;;) {
        const int d = B->wdone.v.load(std::memory_order_acquire);
        if(d >= NWORKERS) break;
        if(d != last) { last = d; dl = clk::now() + B_TIMEOUT; }
        else if(clk::now() > dl) {
          fail("phase B: a worker never returned from commit_wait even after "
               "repeated notify_all (wake-up irrecoverably lost)");
        }
        ec->notify_all();
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
    }

    for(auto& t : th) t.join();

    if(ec->num_waiters() != 0) {
      fail("phase B: waiters still registered after every worker finished");
    }

    if(clk::now() - t0 > TIME_BUDGET) break;
  }

  std::fprintf(stderr,
    "no bug found; rounds=%d sb-trials=%llu parked=%llu canceled=%llu\n",
    round, (unsigned long long)seq,
    (unsigned long long)S->parked.v.load(),
    (unsigned long long)S->canceled.v.load());

  // the notifier destructor asserts that no prewaiter/waiter leaked
  delete ec;
  delete S;
  delete B;

  return 0;
}

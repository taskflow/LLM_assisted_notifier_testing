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
// ---------------------------------------------------------------------------
namespace {

using clk = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::microseconds;

// packed round descriptor:
//   bits  0..15 : remaining items in this round
//   bit   16    : strict flag (each consumer may take at most one item)
//   bits 32..63 : round number
constexpr uint64_t REM_MASK    = 0xffffull;
constexpr uint64_t STRICT_BIT  = 1ull << 16;
constexpr uint64_t ROUND_SHIFT = 32;

constexpr int      STALL_MS    = 2500;    // no-progress threshold inside a round
constexpr uint64_t MAX_ROUNDS  = 100000;
constexpr int      BUDGET_MS   = 13000;   // time budget for the round loop

inline uint64_t pk_rem(uint64_t p)    { return p & REM_MASK; }
inline bool     pk_strict(uint64_t p) { return (p & STRICT_BIT) != 0; }
inline uint64_t pk_round(uint64_t p)  { return p >> ROUND_SHIFT; }

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {
    if(s == 0) s = 1;
  }
  uint32_t next() {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return static_cast<uint32_t>(s >> 32);
  }
};

inline void spin_pause(unsigned n) {
  for(volatile unsigned i = 0; i < n; ++i) { }
}

struct Shared {
  std::atomic<uint64_t>  pool  {0};   // packed round descriptor
  std::atomic<int>       done  {0};
  std::atomic<int>       exited{0};
  std::atomic<uint64_t>  job   {0};   // producer trigger (round number)
  std::atomic<int>       nmode {0};   // 0: notify_all, 1: notify_n, 2: k*notify_one
  std::atomic<uint64_t>  ncount{0};
  std::atomic<int>       who   {-1};  // -1: main only, -2: everybody, >=0: producer id
  std::atomic<long long> takes {0};
};

void do_notify(tf::NonblockingNotifier* nf, int mode, uint64_t count) {
  switch(mode) {
    case 0:  nf->notify_all();                 break;
    case 1:  nf->notify_n((size_t)count);      break;
    default: for(uint64_t i = 0; i < count; ++i) nf->notify_one(); break;
  }
}

// ------------------------------ consumer -----------------------------------
void consumer_fn(tf::NonblockingNotifier* nf, Shared* sh, size_t wid) {

  Rng rng(static_cast<uint64_t>(wid) + 7919u);
  uint64_t my_last = ~0ull;   // last round in which this consumer took an item

  auto eligible = [&](uint64_t p) -> bool {
    if(pk_rem(p) == 0) return false;
    if(pk_strict(p) && pk_round(p) == my_last) return false;
    return true;
  };

  auto try_take = [&]() -> bool {
    uint64_t p = sh->pool.load(std::memory_order_seq_cst);
    for(;;) {
      if(!eligible(p)) return false;
      if(sh->pool.compare_exchange_weak(p, p - 1,
                                        std::memory_order_seq_cst,
                                        std::memory_order_seq_cst)) {
        my_last = pk_round(p);
        return true;
      }
    }
  };

  for(;;) {

    while(try_take()) {
      sh->takes.fetch_add(1, std::memory_order_relaxed);
      spin_pause(rng.next() & 7u);
    }

    if(sh->done.load(std::memory_order_seq_cst)) break;

    spin_pause(rng.next() & 63u);

    nf->prepare_wait(wid);

    // ---- deliberately widen the prepare_wait / commit_wait race window ----
    unsigned k = rng.next() % 10u;                 // 0..9
    spin_pause(rng.next() & ((1u << k) - 1u));     // 0..511 pauses
    if((rng.next() & 7u) == 0) std::this_thread::yield();
    // -----------------------------------------------------------------------

    if(eligible(sh->pool.load(std::memory_order_seq_cst)) ||
       sh->done.load(std::memory_order_seq_cst)) {
      nf->cancel_wait(wid);
      continue;
    }

    nf->commit_wait(wid);
  }

  sh->exited.fetch_add(1, std::memory_order_seq_cst);
}

// ------------------------------ producer -----------------------------------
void producer_fn(tf::NonblockingNotifier* nf, Shared* sh, int pid) {

  Rng rng(static_cast<uint64_t>(pid) * 104729u + 31u);
  uint64_t last = 0;

  for(;;) {
    unsigned idle = 0;
    for(;;) {
      if(sh->done.load(std::memory_order_seq_cst)) return;
      uint64_t j = sh->job.load(std::memory_order_acquire);
      if(j != last) { last = j; break; }
      ++idle;
      if((idle & 0x3fu) == 0) std::this_thread::yield();
      if(idle > 20000u) { std::this_thread::sleep_for(microseconds(50)); idle = 0; }
      spin_pause(2);
    }

    int who = sh->who.load(std::memory_order_relaxed);
    if(who != -2 && who != pid) continue;        // not the designated notifier

    int      m = sh->nmode.load(std::memory_order_relaxed);
    uint64_t c = sh->ncount.load(std::memory_order_relaxed);

    spin_pause(rng.next() & 63u);
    do_notify(nf, m, c);
  }
}

} // namespace

// --------------------------------- main ------------------------------------
int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  unsigned W = (hc < 4u) ? 4u : ((hc > 8u) ? 8u : hc);   // consumers / waiters
  int      P = (hc >= 4u) ? 2 : 1;                       // notifier helper threads

  tf::NonblockingNotifier nf(W);
  Shared sh;

  std::vector<std::thread> cs, ps;
  cs.reserve(W);
  ps.reserve((size_t)P);
  for(unsigned i = 0; i < W; ++i) cs.emplace_back(consumer_fn, &nf, &sh, (size_t)i);
  for(int i = 0; i < P; ++i)      ps.emplace_back(producer_fn, &nf, &sh, i);

  Rng rng(0xC0FFEEull);
  const auto T0 = clk::now();

  uint64_t total_produced = 0;
  uint64_t rounds_done    = 0;

  for(uint64_t r = 1; r <= MAX_ROUNDS; ++r) {

    if(clk::now() - T0 > milliseconds(BUDGET_MS)) break;

    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)r);

    bool     strict = ((rng.next() & 1u) != 0);
    uint64_t count  = strict ? (uint64_t)W : (uint64_t)(1u + rng.next() % W);
    int      m      = strict ? (int)(rng.next() & 1u)     // notify_all / notify_n(W)
                             : (int)(rng.next() % 3u);    // all / n(k) / k*one
    uint64_t ncount = strict ? (uint64_t)W : count;

    int who;
    switch(rng.next() % 4u) {
      case 0:  who = -1;    break;   // only main notifies
      case 1:  who = 0;     break;   // only producer 0 notifies
      case 2:  who = P - 1; break;   // only the last producer notifies
      default: who = -2;    break;   // everybody notifies (max contention)
    }

    // every ~8th round: let the full waiter set park in the stack first
    if((rng.next() & 7u) == 0) {
      auto q0 = clk::now();
      while(nf.num_waiters() < (size_t)W && (clk::now() - q0) < milliseconds(5)) {
        std::this_thread::sleep_for(microseconds(20));
      }
    }

    sh.nmode.store(m, std::memory_order_relaxed);
    sh.ncount.store(ncount, std::memory_order_relaxed);
    sh.who.store(who, std::memory_order_relaxed);

    uint64_t desc = (r << ROUND_SHIFT) | (strict ? STRICT_BIT : 0ull) | count;
    total_produced += count;

    sh.pool.store(desc, std::memory_order_seq_cst);   // publish the predicate
    sh.job.store(r, std::memory_order_release);       // release the helpers

    if(who == -1 || who == -2) {
      spin_pause(rng.next() & 255u);                  // vary the notify phase
      do_notify(&nf, m, ncount);
    }

    // ---- wait for the round to complete, with stall detection --------------
    auto     last_change = clk::now();
    uint64_t last_rem    = count;
    unsigned it          = 0;

    for(;;) {
      uint64_t cur = sh.pool.load(std::memory_order_seq_cst);
      uint64_t rem = pk_rem(cur);
      if(rem == 0) break;

      auto now = clk::now();
      if(rem != last_rem) {
        last_rem    = rem;
        last_change = now;
      }
      else if(now - last_change > milliseconds(STALL_MS)) {
        std::fprintf(stderr,
          "stall in round %llu: strict=%d items_left=%llu notify_mode=%d "
          "notifier=%d parked=%zu\n",
          (unsigned long long)r, (int)strict, (unsigned long long)rem, m, who,
          nf.num_waiters());
        // rescue probe: extra notifications are always legal
        for(int k = 0; k < 20; ++k) {
          nf.notify_all();
          std::this_thread::sleep_for(milliseconds(10));
          if(pk_rem(sh.pool.load(std::memory_order_seq_cst)) == 0) {
            fail("lost wakeup: waiters stayed parked while work was available "
                 "(extra notify_all() released them)");
          }
        }
        fail("no progress: waiters never woke up although work was available "
             "and the round was notified");
      }

      if(++it < 100u) spin_pause(64);
      else            std::this_thread::sleep_for(microseconds(100));
    }

    rounds_done = r;
  }

  // ------------------------------ shutdown ----------------------------------
  sh.done.store(1, std::memory_order_seq_cst);
  for(int k = 0; k < 300 && sh.exited.load(std::memory_order_seq_cst) < (int)W; ++k) {
    nf.notify_all();
    std::this_thread::sleep_for(milliseconds(10));
  }
  if(sh.exited.load(std::memory_order_seq_cst) < (int)W) {
    fail("lost wakeup: consumers did not wake up after the shutdown notify_all()");
  }

  for(auto& t : cs) t.join();
  for(auto& t : ps) t.join();

  if(sh.takes.load(std::memory_order_seq_cst) != (long long)total_produced) {
    fail("item accounting mismatch: items were lost or taken twice");
  }

  std::fprintf(stderr, "OK: %llu rounds, %llu items\n",
               (unsigned long long)rounds_done, (unsigned long long)total_produced);
  return 0;
}

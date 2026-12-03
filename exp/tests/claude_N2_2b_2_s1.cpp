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

inline void cpu_pause() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline void spin(unsigned n) {
  for (unsigned i = 0; i < n; ++i) cpu_pause();
}

struct XorShift {
  uint64_t s;
  explicit XorShift(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  unsigned bounded(unsigned n) { return n ? static_cast<unsigned>(next() % n) : 0u; }
};

struct Ctx {
  tf::NonblockingNotifier* nf {nullptr};
  std::atomic<long> work      {0};   // items currently available (the predicate)
  std::atomic<long> published {0};   // items ever made available
  std::atomic<long> consumed  {0};   // items ever taken
  std::atomic<int>  parked    {0};   // consumers inside commit_wait
  std::atomic<int>  alive     {0};   // consumer threads not yet returned
  std::atomic<bool> done      {false};
  unsigned wspin {0};                // extra spin inside the wait window
};

// take one item if any is available
inline bool try_take(Ctx& c) {
  long v = c.work.load(std::memory_order_acquire);
  while (v > 0) {
    if (c.work.compare_exchange_weak(v, v - 1,
                                     std::memory_order_acq_rel,
                                     std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

void consumer_main(Ctx* c, size_t wid, uint64_t seed) {
  XorShift rng(seed);
  for (;;) {
    if (try_take(*c)) {
      c->consumed.fetch_add(1, std::memory_order_release);
      spin(rng.bounded(4));
      continue;
    }
    // ---- two-phase wait protocol -------------------------------------
    c->nf->prepare_wait(wid);

    if (c->wspin) spin(rng.bounded(c->wspin));

    if (try_take(*c)) {                       // predicate re-check
      c->nf->cancel_wait(wid);
      c->consumed.fetch_add(1, std::memory_order_release);
      continue;
    }
    if (c->done.load(std::memory_order_acquire)) {  // shutdown predicate
      c->nf->cancel_wait(wid);
      break;
    }
    c->parked.fetch_add(1, std::memory_order_relaxed);
    c->nf->commit_wait(wid);
    c->parked.fetch_sub(1, std::memory_order_relaxed);
    // ------------------------------------------------------------------
  }
  c->alive.fetch_sub(1, std::memory_order_release);
}

// mode 0: one item + notify_one
// mode 1: burst of items + notify_n(burst)
// mode 2: burst of items + notify_all()
void producer_main(Ctx* c, long items, int mode, unsigned dmax, uint64_t seed) {
  XorShift rng(seed);
  long i = 0;
  while (i < items) {
    long burst = 1;
    if (mode == 1) burst = 1 + static_cast<long>(rng.bounded(4));
    else if (mode == 2) burst = 1 + static_cast<long>(rng.bounded(2));
    if (burst > items - i) burst = items - i;

    unsigned d = dmax ? rng.bounded(dmax + 1) : 0;
    if (d) spin(d);
    else if ((rng.next() & 15u) == 0) std::this_thread::yield();

    // publish first, then notify -- the mandated order
    c->published.fetch_add(burst, std::memory_order_relaxed);
    c->work.fetch_add(burst, std::memory_order_release);

    if (mode == 0) {
      for (long k = 0; k < burst; ++k) c->nf->notify_one();
    }
    else if (mode == 1) {
      c->nf->notify_n(static_cast<size_t>(burst));
    }
    else {
      c->nf->notify_all();
    }
    i += burst;
  }
}

} // namespace

int main() {

  const auto t_start         = clk::now();
  const auto global_deadline = t_start + std::chrono::milliseconds(16000);

  unsigned hw = std::thread::hardware_concurrency();
  if (hw < 2) hw = 2;

  std::vector<unsigned> Ts;
  auto addT = [&](unsigned v) {
    if (v < 2)  v = 2;
    if (v > 16) v = 16;
    Ts.push_back(v);
  };
  addT(2); addT(3); addT(hw > 2 ? hw - 1 : 2); addT(hw); addT(hw + 1); addT(2 * hw);

  const unsigned Ps[]      = {1u, 2u, 4u};
  const unsigned delays[]  = {0u, 8u, 64u, 400u};
  const unsigned wspins[]  = {0u, 12u};

  const size_t nT = Ts.size(), nP = 3, nM = 3, nD = 4, nW = 2;

  uint64_t seed = 0xC0FFEEull ^ static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          t_start.time_since_epoch()).count());

  for (unsigned round = 1; round <= 1000000u; ++round) {

    if (clk::now() >= global_deadline) break;

    std::fprintf(stderr, "ROUND %u\n", round);

    // --- configuration for this round (T varies fastest) -----------------
    const unsigned T     = Ts[round % nT];
    const int      mode  = static_cast<int>((round / nT) % nM);
    const unsigned dmax  = delays[(round / (nT * nM)) % nD];
    const unsigned P     = Ps[(round / (nT * nM * nD)) % nP];
    const unsigned wspin = wspins[(round / (nT * nM * nD * nP)) % nW];

    long items = 3000;
    if (dmax >= 8)   items = 1500;
    if (dmax >= 64)  items = 900;
    if (dmax >= 400) items = 500;

    // heap allocated and intentionally leaked on the failure path so that
    // fail()/exit() cannot trip the notifier's destructor assertion while
    // threads are still parked inside it.
    Ctx* c = new Ctx();
    c->nf    = new tf::NonblockingNotifier(T);
    c->wspin = wspin;
    c->alive.store(static_cast<int>(T), std::memory_order_relaxed);

    std::vector<std::thread> cons, prod;
    cons.reserve(T);
    prod.reserve(P);

    for (unsigned i = 0; i < T; ++i) {
      cons.emplace_back(consumer_main, c, static_cast<size_t>(i),
                        seed + 0x1000u * round + i);
    }

    // let every consumer reach the parked state first: this makes the very
    // first notifications exercise the committed-waiter stack/unpark path.
    {
      auto w0 = clk::now();
      while (c->parked.load(std::memory_order_relaxed) < static_cast<int>(T) &&
             clk::now() - w0 < std::chrono::milliseconds(50)) {
        std::this_thread::yield();
      }
    }

    const long per = items / static_cast<long>(P);
    const long rem = items % static_cast<long>(P);
    for (unsigned p = 0; p < P; ++p) {
      long n = per + (static_cast<long>(p) < rem ? 1 : 0);
      prod.emplace_back(producer_main, c, n, mode, dmax,
                        seed + 0x777u * round + 31u * p + 7u);
    }

    // ---------------- progress monitor / bug oracle ----------------------
    const auto round_deadline =
      std::min(global_deadline, clk::now() + std::chrono::seconds(4));

    long last = -1;
    auto last_change = clk::now();

    for (;;) {
      const long got = c->consumed.load(std::memory_order_acquire);
      if (got >= items) break;

      const auto now = clk::now();
      if (got != last) {
        last = got;
        last_change = now;
      }
      else {
        const long pend = c->published.load(std::memory_order_relaxed) - got;
        if (pend > 0 && now - last_change > std::chrono::milliseconds(3000)) {
          std::fprintf(stderr,
            "  stall: T=%u P=%u mode=%d dmax=%u wspin=%u consumed=%ld "
            "published=%ld work=%ld parked=%d num_waiters=%zu\n",
            T, P, mode, dmax, wspin, got,
            c->published.load(std::memory_order_relaxed),
            c->work.load(std::memory_order_relaxed),
            c->parked.load(std::memory_order_relaxed),
            c->nf->num_waiters());
          fail("lost wakeup: no consumer made progress for 3s while work was "
               "available and notifications had already been issued");
        }
      }
      if (now >= round_deadline) break;   // out of budget, wind the round down
      std::this_thread::sleep_for(std::chrono::microseconds(300));
    }

    for (auto& t : prod) t.join();

    // ---------------- shutdown -------------------------------------------
    c->done.store(true, std::memory_order_seq_cst);
    {
      auto sd = clk::now();
      while (c->alive.load(std::memory_order_acquire) > 0) {
        c->nf->notify_all();
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        if (clk::now() - sd > std::chrono::seconds(5)) {
          std::fprintf(stderr,
            "  shutdown stall: alive=%d parked=%d num_waiters=%zu work=%ld\n",
            c->alive.load(std::memory_order_relaxed),
            c->parked.load(std::memory_order_relaxed),
            c->nf->num_waiters(),
            c->work.load(std::memory_order_relaxed));
          fail("lost wakeup: parked consumers not released by repeated "
               "notify_all() for 5s");
        }
      }
    }
    for (auto& t : cons) t.join();

    // ---------------- invariants -----------------------------------------
    if (c->work.load(std::memory_order_relaxed) != 0) {
      fail("consumers exited while work items were still available");
    }
    if (c->consumed.load(std::memory_order_relaxed) !=
        c->published.load(std::memory_order_relaxed)) {
      fail("consumed count does not match published count");
    }
    if (c->nf->num_waiters() != 0) {
      fail("notifier still reports committed waiters after all threads joined");
    }

    delete c->nf;   // destructor asserts the notifier state is clean
    delete c;
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

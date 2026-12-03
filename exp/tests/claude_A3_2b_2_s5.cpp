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
// Lost-wakeup stress test for tf::AtomicNotifier
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

constexpr int    MAX_ROUNDS = 30000;   // hard bound on rounds
constexpr double BUDGET_S   = 14.0;    // no new round starts after this
constexpr double ARRIVE_S   = 5.0;     // barrier arrival timeout
constexpr double STALL_S    = 4.0;     // "no progress" threshold
constexpr double RESCUE_S   = 1.0;     // time given to the rescue notify_all

inline double since(const clk::time_point& t) {
  return std::chrono::duration<double>(clk::now() - t).count();
}

// coarse delay (~tens of cycles per step on x86)
inline void pause_n(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    static volatile unsigned s_sink;
    s_sink = s_sink + 1u;
#endif
  }
}

std::atomic<unsigned> g_blackhole{0};

// fine delay: a dependent multiply chain, ~4 cycles per step, so the sweep
// resolution is far below one microsecond.
inline void tiny_delay(unsigned n) {
  unsigned x = n + 1u;
  for(unsigned i = 0; i < n; ++i) x = x * 1664525u + 1013904223u;
  g_blackhole.store(x, std::memory_order_relaxed);
}

enum : int { R_IDLE = 0, R_WAITER = 1, R_NOISE = 2 };

struct Ctx {
  tf::AtomicNotifier*            nf;
  int                            K;
  std::vector<std::atomic<int>>  role;
  std::atomic<unsigned>          gen{0};
  std::atomic<int>               arrived{0};
  std::atomic<int>               done{0};
  std::atomic<int>               pred{0};
  std::atomic<int>               go{0};
  std::atomic<int>               stop{0};
  std::atomic<int>               noise_iters{200};

  explicit Ctx(int k)
    : nf(new tf::AtomicNotifier(static_cast<size_t>(k))),  // leaked on purpose
      K(k), role(k) {
    for(int i = 0; i < k; ++i) role[i].store(R_IDLE, std::memory_order_relaxed);
  }
};

void worker(Ctx* c, int id) {

  unsigned my = 1;

  for(;;) {

    // ---- wait for the next round to be published -------------------------
    unsigned spins = 0;
    while(c->gen.load(std::memory_order_acquire) != my) {
      if(c->stop.load(std::memory_order_relaxed)) return;
      if(++spins < 256) {
        pause_n(4);
      }
      else {
        spins = 0;
        std::this_thread::yield();
      }
    }

    const int r = c->role[id].load(std::memory_order_relaxed);

    if(r != R_IDLE) {

      c->arrived.fetch_add(1, std::memory_order_release);

      // tight rendezvous: everybody leaves this spin at nearly the same time
      unsigned gs = 0;
      while(c->go.load(std::memory_order_acquire) == 0) {
        pause_n(1);
        if(++gs > 5000) { gs = 0; std::this_thread::yield(); }
      }

      if(r == R_WAITER) {
        // documented usage of the notifier
        while(c->pred.load(std::memory_order_seq_cst) == 0) {
          c->nf->prepare_wait(static_cast<size_t>(id));
          if(c->pred.load(std::memory_order_seq_cst) != 0) {
            c->nf->cancel_wait(static_cast<size_t>(id));
            break;
          }
          c->nf->commit_wait(static_cast<size_t>(id));
        }
      }
      else {
        // waiter-count churn only; deliberately never notifies, so that a
        // genuinely lost wakeup is not accidentally rescued
        const int n = c->noise_iters.load(std::memory_order_relaxed);
        for(int k = 0; k < n; ++k) {
          c->nf->prepare_wait(static_cast<size_t>(id));
          c->nf->cancel_wait(static_cast<size_t>(id));
        }
      }

      c->done.fetch_add(1, std::memory_order_release);
    }

    ++my;
  }
}

} // namespace

int main() {

  int hc = static_cast<int>(std::thread::hardware_concurrency());
  if(hc <= 0) hc = 4;
  int K = hc * 2;                 // deliberate oversubscription
  if(K < 4)  K = 4;
  if(K > 32) K = 32;

  Ctx* c = new Ctx(K);

  std::vector<std::thread> ts;
  ts.reserve(static_cast<size_t>(K));
  for(int i = 0; i < K; ++i) ts.emplace_back(worker, c, i);

  const auto t_begin = clk::now();
  char msg[640];
  int  round = 0;
  int  last  = 0;

  for(round = 1; round <= MAX_ROUNDS; ++round) {

    if(since(t_begin) > BUDGET_S) { --round; break; }

    std::fprintf(stderr, "ROUND %d\n", round);
    last = round;

    // ---- role assignment -------------------------------------------------
    const int mode = round & 3;
    const int base = round % K;
    int W = 0, P = 0;

    for(int i = 0; i < K; ++i) c->role[i].store(R_IDLE, std::memory_order_relaxed);

    if(mode == 0) {                       // single waiter, notify_one
      c->role[base].store(R_WAITER, std::memory_order_relaxed);
      W = 1; P = 1;
    }
    else if(mode == 1) {                  // all waiters, notify_all
      for(int i = 0; i < K; ++i) c->role[i].store(R_WAITER, std::memory_order_relaxed);
      W = K; P = K;
    }
    else if(mode == 2) {                  // half waiters + noise, notify_n
      const int half = K / 2;
      for(int j = 0; j < half; ++j)
        c->role[(base + j) % K].store(R_WAITER, std::memory_order_relaxed);
      for(int j = half; j < K; ++j)
        c->role[(base + j) % K].store(R_NOISE, std::memory_order_relaxed);
      W = half; P = K;
    }
    else {                                // single waiter drowned in count churn
      c->role[base].store(R_WAITER, std::memory_order_relaxed);
      for(int j = 1; j < K; ++j)
        c->role[(base + j) % K].store(R_NOISE, std::memory_order_relaxed);
      W = 1; P = K;
    }

    c->pred.store(0, std::memory_order_relaxed);
    c->arrived.store(0, std::memory_order_relaxed);
    c->done.store(0, std::memory_order_relaxed);
    c->go.store(0, std::memory_order_relaxed);
    c->noise_iters.store(150 + (round % 120), std::memory_order_relaxed);

    c->gen.store(static_cast<unsigned>(round), std::memory_order_release);

    // ---- barrier: everybody in position ----------------------------------
    {
      const auto t = clk::now();
      while(c->arrived.load(std::memory_order_acquire) != P) {
        if(since(t) > ARRIVE_S) {
          std::snprintf(msg, sizeof(msg),
            "round %d (mode %d): only %d of %d participants reached the round "
            "barrier within %.0fs; a thread is most likely still parked inside "
            "commit_wait from an earlier round (lost wakeup)",
            round, mode, c->arrived.load(std::memory_order_relaxed), P, ARRIVE_S);
          fail(msg);
        }
        pause_n(16);
        std::this_thread::yield();
      }
    }

    // ---- swept timing so the notify lands inside the race window ---------
    const unsigned fine   = static_cast<unsigned>(round % 96);           // ~0-400ns
    const unsigned coarse = static_cast<unsigned>((round / 96) % 4);     // pause steps
    const int      prof   = (round / (96 * 4)) % 3;                      // 0/yield/sleep

    c->go.store(1, std::memory_order_release);

    if(prof == 1)      std::this_thread::yield();
    else if(prof == 2) std::this_thread::sleep_for(std::chrono::microseconds(40));

    pause_n(coarse * 8);
    tiny_delay(fine);

    // predicate first, then notify (documented notifier-side protocol)
    c->pred.store(1, std::memory_order_seq_cst);

    switch(mode) {
      case 1:  c->nf->notify_all(); break;
      case 2:  c->nf->notify_n(static_cast<size_t>(W)); break;   // W wakes for W waiters
      default: c->nf->notify_one(); break;                       // 1 wake for 1 waiter
    }

    // ---- completion / stall detection ------------------------------------
    {
      const auto t = clk::now();
      bool stalled = false;

      for(;;) {
        if(c->done.load(std::memory_order_acquire) == P) break;
        if(since(t) > STALL_S) { stalled = true; break; }
        pause_n(32);
        if(since(t) > 0.002) std::this_thread::sleep_for(std::chrono::microseconds(100));
      }

      if(stalled) {
        const int stuck = P - c->done.load(std::memory_order_acquire);

        // Proof step: the predicate is already true and the notification has
        // already been issued.  If an extra notify_all() sets them free, the
        // earlier notification was lost.
        c->nf->notify_all();

        const auto t2 = clk::now();
        while(c->done.load(std::memory_order_acquire) != P && since(t2) < RESCUE_S) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        if(c->done.load(std::memory_order_acquire) == P) {
          std::snprintf(msg, sizeof(msg),
            "round %d (mode %d, W=%d, fine=%u, coarse=%u, prof=%d): %d waiter(s) "
            "remained blocked in commit_wait for %.1fs although the predicate was "
            "set before the notification; an additional notify_all() released "
            "them => LOST WAKEUP",
            round, mode, W, fine, coarse, prof, stuck, STALL_S);
          fail(msg);
        }

        std::snprintf(msg, sizeof(msg),
          "round %d (mode %d, W=%d, fine=%u, coarse=%u, prof=%d): %d waiter(s) "
          "never returned from commit_wait (predicate true, notify issued, even a "
          "rescue notify_all() did not help) => DEADLOCK",
          round, mode, W, fine, coarse, prof, stuck);
        fail(msg);
      }
    }

    // ---- bookkeeping invariant ------------------------------------------
    if(c->nf->num_waiters() != 0) {
      std::snprintf(msg, sizeof(msg),
        "round %d (mode %d): internal waiter count is %zu after every participant "
        "finished (expected 0) => waiter accounting corrupted",
        round, mode, c->nf->num_waiters());
      fail(msg);
    }
  }

  c->stop.store(1, std::memory_order_relaxed);
  for(auto& t : ts) t.join();

  std::fprintf(stderr,
    "no bug found: %d rounds completed with %d threads in %.1fs\n",
    last, K, since(t_begin));

  return 0;
}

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

constexpr size_t NW    = 3;    // number of waiter threads (waiter ids 0..NW-1)
constexpr int    ITERS = 400;  // protocol iterations per round

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline void spin(uint32_t n) { for (uint32_t i = 0; i < n; ++i) cpu_relax(); }

inline uint32_t xs(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

template <typename P>
inline void spin_until(P p) {
  uint32_t k = 0;
  while (!p()) {
    if (++k & 1023u) cpu_relax();
    else             std::this_thread::yield();
  }
}

// simple sense-less (generation based) barrier; no blocking primitives involved
struct SpinBarrier {
  explicit SpinBarrier(int n) : _n(n) {}
  void wait() {
    int g = _gen.load(std::memory_order_acquire);
    if (_cnt.fetch_add(1, std::memory_order_acq_rel) + 1 == _n) {
      _cnt.store(0, std::memory_order_relaxed);
      _gen.fetch_add(1, std::memory_order_release);
    }
    else {
      uint32_t k = 0;
      while (_gen.load(std::memory_order_acquire) == g) {
        if (++k & 255u) cpu_relax();
        else            std::this_thread::yield();
      }
    }
  }
  const int _n;
  std::atomic<int> _cnt{0};
  std::atomic<int> _gen{0};
};

void run_round(int round) {

  tf::NonblockingNotifier nf(NW);

  SpinBarrier bar(static_cast<int>(NW) + 1);

  std::atomic<int>      pred{0};      // user predicate
  std::atomic<int>      entered{0};   // waiters that reached the prepare/commit window
  std::atomic<int>      fired{0};     // notifier has completed its notify call
  std::atomic<int>      done{0};      // waiters that returned from the protocol
  std::atomic<int>      mode{0};
  std::atomic<int>      finished{0};
  std::atomic<uint64_t> progress{0};

  std::vector<std::thread> ths;
  ths.reserve(NW + 1);

  // ---------------------------------------------------------------- waiters
  for (size_t w = 0; w < NW; ++w) {
    ths.emplace_back([&, w] {
      uint32_t rng = 0x9e3779b9u ^ static_cast<uint32_t>(round * 7919 + (int)w * 104729 + 1);
      for (int i = 0; i < ITERS; ++i) {

        bar.wait();                                     // iteration starts
        const int md = mode.load(std::memory_order_relaxed);

        if (md == 3) spin(xs(rng) % 64u);

        if (pred.load(std::memory_order_seq_cst) == 0) {

          nf.prepare_wait(w);                           // ---- phase 1

          if (md == 3) spin(xs(rng) % 32u);

          if (pred.load(std::memory_order_seq_cst) != 0) {
            nf.cancel_wait(w);
          }
          else {
            // we are now strictly between prepare_wait() and commit_wait()
            entered.fetch_add(1, std::memory_order_release);

            if (md != 3) {
              // deterministic interleaving: let the notifier run its whole
              // notification *inside* this window before we commit.
              spin_until([&] { return fired.load(std::memory_order_acquire) != 0; });
            }
            else {
              spin(xs(rng) % 128u);                     // racy interleaving
            }

            nf.commit_wait(w);                          // ---- phase 2
          }
        }

        done.fetch_add(1, std::memory_order_release);
        progress.fetch_add(1, std::memory_order_relaxed);
        bar.wait();                                     // iteration ends
      }
      finished.fetch_add(1, std::memory_order_release);
    });
  }

  // --------------------------------------------------------------- notifier
  ths.emplace_back([&] {
    uint32_t rng = 0x85ebca6bu ^ static_cast<uint32_t>(round * 2654435761u + 12345u);
    for (int i = 0; i < ITERS; ++i) {

      const int md = i & 3;
      pred.store(0, std::memory_order_relaxed);
      entered.store(0, std::memory_order_relaxed);
      fired.store(0, std::memory_order_relaxed);
      done.store(0, std::memory_order_relaxed);
      mode.store(md, std::memory_order_relaxed);

      bar.wait();                                       // iteration starts

      bool spam = false;

      if (md != 3) {
        // wait until every waiter sits between prepare_wait and commit_wait
        spin_until([&] { return entered.load(std::memory_order_acquire) == (int)NW; });

        pred.store(1, std::memory_order_seq_cst);       // publish the predicate

        if (md == 0) {
          // consumes all NW pre-waiters -> nobody may park
          nf.notify_all();
        }
        else if (md == 1) {
          // one notification per pre-waiter -> nobody may park
          for (size_t k = 0; k < NW; ++k) nf.notify_one();
        }
        else {
          // releases NW-1 pre-waiters; the last one legitimately parks
          nf.notify_n(NW - 1);
          spam = true;
        }
        fired.store(1, std::memory_order_release);
      }
      else {
        spin(xs(rng) % 128u);
        pred.store(1, std::memory_order_seq_cst);
        switch (xs(rng) % 3u) {
          case 0:  nf.notify_one();                        break;
          case 1:  nf.notify_n(1 + (size_t)(xs(rng) % NW)); break;
          default: nf.notify_all();                        break;
        }
        fired.store(1, std::memory_order_release);
        spam = true;
      }

      if (spam) {
        // repeated notify_all must eventually release every parked waiter
        uint32_t k = 0;
        while (done.load(std::memory_order_acquire) != (int)NW) {
          nf.notify_all();
          if (++k & 63u) cpu_relax();
          else           std::this_thread::yield();
        }
      }

      progress.fetch_add(1, std::memory_order_relaxed);
      bar.wait();                                       // iteration ends
    }
    finished.fetch_add(1, std::memory_order_release);
  });

  // --------------------------------------------------------------- watchdog
  uint64_t last   = progress.load(std::memory_order_relaxed);
  auto     lastch = clk::now();
  while (finished.load(std::memory_order_acquire) != (int)(NW + 1)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    uint64_t p = progress.load(std::memory_order_relaxed);
    if (p != last) { last = p; lastch = clk::now(); }
    else if (clk::now() - lastch > std::chrono::seconds(5)) {
      fail("no progress for 5s: a thread never returned from commit_wait - the "
           "notification issued between prepare_wait and commit_wait was lost "
           "(or the two-phase protocol deadlocked)");
    }
  }

  for (auto& t : ths) t.join();

  if (nf.num_waiters() != 0) {
    fail("waiters are still registered as parked after the round completed");
  }
}

} // namespace

int main() {

  const auto t0     = clk::now();
  const auto budget = std::chrono::seconds(15);

  for (int round = 0; round < 100000; ++round) {

    if (clk::now() - t0 > budget) break;

    std::fprintf(stderr, "ROUND %d\n", round);
    run_round(round);
  }

  return 0;
}

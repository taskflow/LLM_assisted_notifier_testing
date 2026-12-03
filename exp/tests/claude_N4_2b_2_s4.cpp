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

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

// ---- tunables -------------------------------------------------------------
constexpr int  MAX_ROUNDS  = 1000000;                        // bounded by time
constexpr auto TIME_BUDGET = std::chrono::milliseconds(14000);
constexpr auto STALL_LIMIT = std::chrono::milliseconds(3000); // no progress
constexpr auto PHASE_LIMIT = std::chrono::milliseconds(5000); // hard cap
constexpr int  BURSTS      = 40;                              // bursts / round
// ---------------------------------------------------------------------------

struct Ctx {
  tf::NonblockingNotifier          notifier;
  std::atomic<long long>           work{0};      // wait predicate (items)
  std::atomic<unsigned long long>  consumed{0};
  std::atomic<unsigned long long>  token{0};     // round acknowledgement token
  std::atomic<unsigned>            acks{0};
  std::atomic<unsigned>            exited{0};
  std::atomic<bool>                stop{false};
  explicit Ctx(size_t n) : notifier(n) {}
};

size_t NC = 4;   // number of consumer threads == number of waiter slots

// Consumer follows exactly the documented two-phase wait protocol.
void consumer(Ctx* c, size_t wid) {

  uint64_t rng = 0x9E3779B97F4A7C15ull * (uint64_t(wid) + 1) + 0x12345;
  unsigned long long mytok = 0;

  for (;;) {

    // acknowledge the current round token (proves this thread is responsive)
    unsigned long long t = c->token.load(std::memory_order_acquire);
    if (t != mytok) {
      mytok = t;
      c->acks.fetch_add(1, std::memory_order_acq_rel);
    }

    if (c->stop.load(std::memory_order_acquire)) break;

    // fast path: try to grab an item
    long long w = c->work.load(std::memory_order_acquire);
    bool took = false;
    while (w > 0) {
      if (c->work.compare_exchange_weak(w, w - 1,
                                        std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
        c->consumed.fetch_add(1, std::memory_order_acq_rel);
        took = true;
        break;
      }
    }
    if (took) continue;

    // ---- two-phase wait ---------------------------------------------------
    c->notifier.prepare_wait(wid);

    // widen the prepare_wait / commit_wait race window by a random amount
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    unsigned d = static_cast<unsigned>(rng % 96u);
    for (unsigned k = 0; k < d; ++k) cpu_relax();
    if (((rng >> 8) & 15u) == 0u) std::this_thread::yield();

    if (c->work.load(std::memory_order_acquire) > 0 ||
        c->stop.load(std::memory_order_acquire)     ||
        c->token.load(std::memory_order_acquire) != mytok) {
      c->notifier.cancel_wait(wid);
      continue;
    }
    c->notifier.commit_wait(wid);
    // ----------------------------------------------------------------------
  }

  c->exited.fetch_add(1, std::memory_order_acq_rel);
}

// Wait until 'target' items have been consumed. No notifications are issued
// here on purpose: with a correct notifier the notifications already sent are
// sufficient, so a stall means a wake-up was lost.
void wait_consumed(Ctx& c, unsigned long long target) {
  unsigned long long last = c.consumed.load(std::memory_order_acquire);
  auto tlast  = clk::now();
  auto tstart = tlast;
  unsigned spins = 0;
  while (last < target) {
    for (int i = 0; i < 32; ++i) cpu_relax();
    if ((++spins & 255u) == 0u) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    } else {
      std::this_thread::yield();
    }
    unsigned long long cur = c.consumed.load(std::memory_order_acquire);
    auto now = clk::now();
    if (cur != last) { last = cur; tlast = now; }
    if (now - tlast > STALL_LIMIT) {
      fail("lost wakeup: work is pending and was notified, but no consumer "
           "made progress for 3s (waiters are stuck in the wait protocol)");
    }
    if (now - tstart > PHASE_LIMIT) {
      fail("lost wakeup: a notified burst was never fully consumed within 5s");
    }
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  NC = std::min<size_t>(std::max<size_t>(4u, 2u * hw), 32u);

  Ctx ctx(NC);

  std::vector<std::thread> threads;
  threads.reserve(NC);
  for (size_t i = 0; i < NC; ++i) threads.emplace_back(consumer, &ctx, i);

  const auto t0 = clk::now();
  unsigned long long produced = 0;

  for (int r = 1; r <= MAX_ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %d\n", r);

    if (clk::now() - t0 > TIME_BUDGET) break;

    const size_t K         = 1 + static_cast<size_t>((r - 1)) % NC; // burst size
    const bool   wait_park = ((r & 1) == 0);

    for (int b = 0; b < BURSTS; ++b) {

      if (clk::now() - t0 > TIME_BUDGET) break;

      // let the consumers settle into the wait protocol (bounded)
      if (wait_park) {
        auto ws = clk::now();
        while (ctx.notifier.num_waiters() < NC) {
          if (clk::now() - ws > std::chrono::microseconds(300)) break;
          cpu_relax();
        }
      } else {
        for (int i = 0; i < 200; ++i) cpu_relax();
      }

      // burst: predicate update immediately followed by a notification
      for (size_t k = 0; k < K; ++k) {
        ctx.work.fetch_add(1, std::memory_order_release);
        ++produced;
        switch ((k + static_cast<size_t>(b)) % 10) {
          case 9:  ctx.notifier.notify_all();  break;
          case 4:  ctx.notifier.notify_n(2);   break;
          default: ctx.notifier.notify_one();  break;
        }
      }

      // strict lost-wakeup oracle: no further notifications from here
      wait_consumed(ctx, produced);
    }

    // ---- acknowledgement barrier: every waiter must still be reachable ----
    ctx.acks.store(0, std::memory_order_seq_cst);
    ctx.token.fetch_add(1, std::memory_order_seq_cst);
    {
      auto ts = clk::now();
      while (ctx.acks.load(std::memory_order_acquire) < NC) {
        ctx.notifier.notify_all();
        std::this_thread::sleep_for(std::chrono::microseconds(200));
        if (clk::now() - ts > PHASE_LIMIT) {
          fail("lost wakeup: not every waiter woke up from repeated "
               "notify_all() at the end of a round (a thread is stuck inside "
               "prepare_wait/commit_wait)");
        }
      }
    }
  }

  // ---- shutdown ------------------------------------------------------------
  ctx.stop.store(true, std::memory_order_seq_cst);
  {
    auto ts = clk::now();
    while (ctx.exited.load(std::memory_order_acquire) < NC) {
      ctx.notifier.notify_all();
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      if (clk::now() - ts > PHASE_LIMIT) {
        fail("lost wakeup: a waiter never woke up at shutdown despite "
             "repeated notify_all()");
      }
    }
  }

  for (auto& t : threads) t.join();

  std::fprintf(stderr, "done: %llu items consumed\n",
               (unsigned long long)ctx.consumed.load());
  return 0;
}

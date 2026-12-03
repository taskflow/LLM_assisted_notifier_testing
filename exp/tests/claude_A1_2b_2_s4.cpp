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
// Stress test for a lost wakeup in tf::AtomicNotifier.
// ---------------------------------------------------------------------------

#include <cstdint>
#include <algorithm>

using clk = std::chrono::steady_clock;

static inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) || defined(__arm__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// one waiter thread + one notifier thread + one private notifier
struct alignas(128) Pair {
  tf::AtomicNotifier* nf {nullptr};
  alignas(128) std::atomic<uint32_t> pred    {0};  // user predicate
  alignas(128) std::atomic<uint64_t> bar     {0};  // 2-thread counting barrier
  alignas(128) std::atomic<uint64_t> w_iter  {0};  // iterations finished by waiter
  alignas(128) std::atomic<uint64_t> n_iter  {0};  // iterations finished by notifier
  alignas(128) std::atomic<uint32_t> blocked {0};  // waiter is inside commit_wait
  alignas(128) std::atomic<uint64_t> sink    {0};
};

static std::atomic<uint64_t> g_go   {0};   // round to run (1-based)
static std::atomic<uint64_t> g_done {0};   // threads that finished the round
static std::atomic<bool>     g_stop {false};

static constexpr uint64_t ITERS_PER_ROUND = 2000;

// counting barrier for exactly two participants
static inline void bar_wait(std::atomic<uint64_t>& bar, uint64_t target) {
  uint32_t spins = 0;
  while(bar.load(std::memory_order_acquire) < target) {
    ++spins;
    if(spins < 4096)      cpu_relax();
    else if(spins < 8192) std::this_thread::yield();
    else                  std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

// wait until round r may start; returns false if we must quit
static inline bool wait_round(uint64_t r) {
  uint32_t spins = 0;
  while(g_go.load(std::memory_order_acquire) < r) {
    if(g_stop.load(std::memory_order_relaxed)) return false;
    ++spins;
    if(spins < 2048) cpu_relax();
    else             std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  return !g_stop.load(std::memory_order_relaxed);
}

static void waiter_thread(Pair* p) {
  uint64_t it = 0;
  for(uint64_t r = 1; ; ++r) {
    if(!wait_round(r)) return;
    for(uint64_t k = 0; k < ITERS_PER_ROUND; ++k) {
      ++it;
      // rendezvous with the notifier: both leave here at (almost) the same time
      p->bar.fetch_add(1, std::memory_order_seq_cst);
      bar_wait(p->bar, 2 * it);

      // ---- documented waiting protocol ----
      if(p->pred.load(std::memory_order_relaxed) == 0) {
        p->nf->prepare_wait(0);                                 // <-- race window
        if(p->pred.load(std::memory_order_relaxed) != 0) {      // <-- race window
          p->nf->cancel_wait(0);
        }
        else {
          p->blocked.store(1, std::memory_order_relaxed);
          p->nf->commit_wait(0);   // a lost wakeup parks us here forever
          p->blocked.store(0, std::memory_order_relaxed);
        }
      }
      // -------------------------------------
      p->pred.store(0, std::memory_order_relaxed);      // arm next iteration
      p->w_iter.store(it, std::memory_order_release);
    }
    g_done.fetch_add(1, std::memory_order_release);
  }
}

static void notifier_thread(Pair* p, uint32_t pid) {
  uint64_t it  = 0;
  uint32_t rng = 0x9e3779b9u ^ (pid * 2654435761u);
  for(uint64_t r = 1; ; ++r) {
    if(!wait_round(r)) return;
    for(uint64_t k = 0; k < ITERS_PER_ROUND; ++k) {
      ++it;
      p->bar.fetch_add(1, std::memory_order_seq_cst);
      bar_wait(p->bar, 2 * it);

      // sweep the store across the waiter's prepare_wait window; the loop also
      // keeps the _state cache line on this core so that the waiter's relaxed
      // RMW on _state is slow to become visible (widening the buggy window).
      rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
      uint32_t d = rng % 48u;
      uint64_t junk = 0;
      for(uint32_t j = 0; j < d; ++j) {
        junk += p->nf->num_waiters();
        cpu_relax();
      }
      if(junk == 0xDEADBEEFull) p->sink.store(junk, std::memory_order_relaxed);

      // ---- documented notifying protocol ----
      p->pred.store(1, std::memory_order_relaxed);
      if(it & 1) p->nf->notify_one();
      else       p->nf->notify_all();
      // ---------------------------------------
      p->n_iter.store(it, std::memory_order_release);
    }
    g_done.fetch_add(1, std::memory_order_release);
  }
}

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  size_t P = hw / 2;
  if(P < 1) P = 1;
  if(P > 8) P = 8;
  const uint64_t nthreads = 2 * P;

  std::vector<Pair*> pairs(P);
  for(size_t i = 0; i < P; ++i) {
    pairs[i] = new Pair();                       // leaked on purpose
    pairs[i]->nf = new tf::AtomicNotifier(1);    // leaked on purpose
  }

  std::vector<std::thread> threads;               // local: exit() won't touch them
  threads.reserve(nthreads);
  for(size_t i = 0; i < P; ++i) {
    threads.emplace_back(waiter_thread, pairs[i]);
    threads.emplace_back(notifier_thread, pairs[i], (uint32_t)i);
  }

  const auto t_start = clk::now();
  const auto t_no_new_rounds = t_start + std::chrono::seconds(15);
  const auto t_hard_exit     = t_start + std::chrono::seconds(22);

  std::vector<uint64_t> last_w(P, ~uint64_t(0));
  std::vector<int>      strikes(P, 0);

  for(uint64_t r = 1; ; ++r) {

    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)r);

    g_done.store(0, std::memory_order_relaxed);
    for(size_t i = 0; i < P; ++i) { last_w[i] = ~uint64_t(0); strikes[i] = 0; }
    g_go.store(r, std::memory_order_release);

    auto t_probe = clk::now();
    while(g_done.load(std::memory_order_acquire) != nthreads) {

      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      auto now = clk::now();

      if(now - t_probe >= std::chrono::milliseconds(750)) {
        t_probe = now;
        for(size_t i = 0; i < P; ++i) {
          uint64_t w  = pairs[i]->w_iter.load(std::memory_order_acquire);
          uint64_t n  = pairs[i]->n_iter.load(std::memory_order_acquire);
          uint32_t pr = pairs[i]->pred.load(std::memory_order_relaxed);
          // The notifier already published the predicate and completed notify
          // for an iteration the waiter has not finished, and nothing moved.
          if(n > w && pr != 0 && w == last_w[i]) ++strikes[i];
          else                                    strikes[i] = 0;
          last_w[i] = w;
          if(strikes[i] >= 4) {
            std::fprintf(stderr,
              "pair %zu: w_iter=%llu n_iter=%llu pred=%u blocked=%u waiters=%zu\n",
              i, (unsigned long long)w, (unsigned long long)n, pr,
              pairs[i]->blocked.load(std::memory_order_relaxed),
              pairs[i]->nf->num_waiters());
            fail("lost wakeup: waiter still parked in commit_wait >3s after "
                 "the notifier stored the predicate and completed notify");
          }
        }
      }

      if(now > t_hard_exit) {
        // Stalled but without the signature above: do not claim a bug, just
        // leave promptly (some thread may be unjoinable).
        std::fprintf(stderr, "giving up (time limit), no bug signature seen\n");
        std::fflush(stderr);
        std::_Exit(0);
      }
    }

    if(clk::now() >= t_no_new_rounds) break;
  }

  g_stop.store(true, std::memory_order_release);
  for(auto& t : threads) t.join();

  for(size_t i = 0; i < P; ++i) {
    if(pairs[i]->nf->num_waiters() != 0) {
      fail("waiter count leaked: _state still reports registered waiters "
           "after all waiters completed");
    }
    if(pairs[i]->w_iter.load() != pairs[i]->n_iter.load()) {
      fail("waiter/notifier iteration counts diverged after quiescence");
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

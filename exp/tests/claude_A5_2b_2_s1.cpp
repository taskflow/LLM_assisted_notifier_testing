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

using clk = std::chrono::steady_clock;

static constexpr uint64_t ITERS = 20000;   // attempts per pair per round

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// fine-grained, non-elidable delay of ~n*(2..5) cycles
static inline void fine_delay(unsigned n) {
  volatile unsigned v = 0;
  for(unsigned i = 0; i < n; ++i) { v = v + i; }
}

struct PairState {
  tf::AtomicNotifier* nf {nullptr};
  alignas(128) std::atomic<uint64_t> start        {0};  // rendezvous (producer -> consumer)
  alignas(128) std::atomic<uint32_t> predicate    {0};  // the user predicate, own line
  alignas(128) std::atomic<uint64_t> cons_done    {0};  // attempts completed by consumer
  alignas(128) std::atomic<uint64_t> notified     {0};  // attempts for which notify_one() returned
  alignas(128) std::atomic<uint64_t> threads_done {0};  // per-round completion counter
  alignas(128) std::atomic<uint64_t> blocked      {0};  // # of real commit_wait() parks
};

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  size_t npairs = hc / 2;
  if(npairs < 1)  npairs = 1;
  if(npairs > 12) npairs = 12;

  std::vector<PairState*> pairs;
  pairs.reserve(npairs);
  for(size_t i = 0; i < npairs; ++i) {
    PairState* p = new PairState();          // intentionally leaked: a stuck waiter
    p->nf = new tf::AtomicNotifier(1);       // must not trip the dtor assertion
    pairs.push_back(p);
  }

  std::atomic<uint64_t> g_round {0};
  std::atomic<bool>     g_abort {false};

  auto wait_round = [&](uint64_t r) -> bool {
    while(g_round.load(std::memory_order_acquire) < r) {
      if(g_abort.load(std::memory_order_relaxed)) return false;
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return !g_abort.load(std::memory_order_relaxed);
  };

  // ------------------------- notifying thread ------------------------------
  auto producer = [&](size_t pi) {
    PairState& p = *pairs[pi];
    uint64_t k = 0;
    for(uint64_t r = 1; ; ++r) {
      if(!wait_round(r)) return;
      for(uint64_t i = 0; i < ITERS; ++i, ++k) {
        unsigned d = static_cast<unsigned>(k % 256);   // sweep the race window
        p.start.store(k + 1, std::memory_order_release);
        fine_delay(d);
        // ---- the racy pair: store predicate, then notify (reads _state) ----
        p.predicate.store(1, std::memory_order_relaxed);
        p.nf->notify_one();
        // -------------------------------------------------------------------
        p.notified.store(k + 1, std::memory_order_release);
        while(p.cons_done.load(std::memory_order_acquire) != k + 1) {
          cpu_relax();
          if(g_abort.load(std::memory_order_relaxed)) return;
        }
      }
      p.threads_done.fetch_add(1, std::memory_order_release);
    }
  };

  // -------------------------- waiting thread -------------------------------
  auto consumer = [&](size_t pi) {
    PairState& p = *pairs[pi];
    uint64_t k = 0;
    for(uint64_t r = 1; ; ++r) {
      if(!wait_round(r)) return;
      uint64_t nblocked = 0;
      for(uint64_t i = 0; i < ITERS; ++i, ++k) {
        while(p.start.load(std::memory_order_acquire) != k + 1) {
          cpu_relax();
          if(g_abort.load(std::memory_order_relaxed)) return;
        }
        // canonical notifier usage
        if(p.predicate.load(std::memory_order_relaxed) == 0) {
          p.nf->prepare_wait(0);
          if(p.predicate.load(std::memory_order_relaxed) != 0) {
            p.nf->cancel_wait(0);
          }
          else {
            ++nblocked;
            p.nf->commit_wait(0);          // a lost wakeup parks here forever
          }
        }
        // consume; the consumer owns the predicate line exclusively afterwards
        p.predicate.store(0, std::memory_order_relaxed);
        p.cons_done.store(k + 1, std::memory_order_release);
      }
      p.blocked.fetch_add(nblocked, std::memory_order_relaxed);
      p.threads_done.fetch_add(1, std::memory_order_release);
    }
  };

  std::vector<std::thread> ths;
  ths.reserve(2 * npairs);
  for(size_t i = 0; i < npairs; ++i) {
    ths.emplace_back(producer, i);
    ths.emplace_back(consumer, i);
  }

  const auto t0            = clk::now();
  const auto start_budget  = std::chrono::milliseconds(15000); // last round may start here
  const auto hard_deadline = std::chrono::milliseconds(23000); // absolute give-up
  const auto stall_limit   = std::chrono::milliseconds(2500);  // suspicion threshold

  std::vector<uint64_t>        last_cd(npairs, 0);
  std::vector<clk::time_point> last_chg(npairs, t0);

  uint64_t r = 0;
  bool timed_out = false;

  while(true) {

    ++r;
    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)r);
    std::fflush(stderr);

    for(size_t i = 0; i < npairs; ++i) {
      last_cd[i]  = pairs[i]->cons_done.load(std::memory_order_acquire);
      last_chg[i] = clk::now();
    }

    g_round.store(r, std::memory_order_release);

    // ---- wait for this round to finish, watchdogging every pair ----
    while(true) {

      bool all = true;
      for(size_t i = 0; i < npairs; ++i) {
        if(pairs[i]->threads_done.load(std::memory_order_acquire) < 2 * r) { all = false; break; }
      }
      if(all) break;

      auto now = clk::now();
      if(now - t0 > hard_deadline) { timed_out = true; break; }

      for(size_t i = 0; i < npairs; ++i) {
        PairState& p = *pairs[i];
        if(p.threads_done.load(std::memory_order_acquire) >= 2 * r) continue;

        uint64_t cd = p.cons_done.load(std::memory_order_acquire);
        if(cd != last_cd[i]) { last_cd[i] = cd; last_chg[i] = now; continue; }
        if(now - last_chg[i] < stall_limit) continue;
        // signature of a lost wakeup: notify_one() already returned for the
        // pending attempt and the predicate is still set, yet no progress.
        if(p.notified.load(std::memory_order_acquire) <= cd) continue;   // producer lagging
        if(p.predicate.load(std::memory_order_relaxed) == 0) continue;   // already consumed

        bool woke = false;
        for(int att = 0; att < 3 && !woke; ++att) {
          p.nf->notify_all();                    // rescue: proves it was parked
          for(int s = 0; s < 50; ++s) {
            if(p.cons_done.load(std::memory_order_acquire) != cd) { woke = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
          }
        }

        char buf[320];
        if(woke) {
          std::snprintf(buf, sizeof(buf),
            "lost wakeup (round %llu, pair %zu, attempt %llu): waiter stayed blocked in "
            "commit_wait() for >2.5s although the predicate was set and notify_one() had "
            "returned; an external notify_all() released it",
            (unsigned long long)r, i, (unsigned long long)cd);
        }
        else {
          std::snprintf(buf, sizeof(buf),
            "permanent stall (round %llu, pair %zu, attempt %llu): waiter never returned from "
            "commit_wait() although the predicate was set and notify_one() had returned, "
            "not even after repeated notify_all()",
            (unsigned long long)r, i, (unsigned long long)cd);
        }
        fail(buf);
      }

      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    if(timed_out) break;
    if(clk::now() - t0 > start_budget) break;
  }

  uint64_t tot_blocked = 0;
  for(auto* p : pairs) tot_blocked += p->blocked.load(std::memory_order_relaxed);

  g_abort.store(true, std::memory_order_release);
  g_round.store(r + 1, std::memory_order_release);

  if(timed_out) {
    std::fprintf(stderr,
      "no bug found (time budget exhausted): %llu rounds, %llu real commit_wait() parks\n",
      (unsigned long long)r, (unsigned long long)tot_blocked);
    std::fflush(stderr);
    std::_Exit(0);   // some thread may still be blocked; never hang in join()
  }

  for(auto& t : ths) t.join();

  std::fprintf(stderr, "no bug found: %llu rounds, %llu real commit_wait() parks\n",
               (unsigned long long)r, (unsigned long long)tot_blocked);
  std::fflush(stderr);
  return 0;
}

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

#include <algorithm>

using namespace std::chrono;

namespace {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#else
  std::this_thread::yield();
#endif
}

struct Shared {
  tf::NonblockingNotifier* nb {nullptr};
  std::atomic<int>       items        {0};   // the wait predicate (work items)
  std::atomic<long long> consumed     {0};
  std::atomic<long long> ticket       {0};
  std::atomic<long long> target       {0};
  std::atomic<int>       active_cons  {0};
  std::atomic<int>       active_prods {0};
  std::atomic<int>       notify_mode  {0};
  std::atomic<int>       prod_done    {0};
  std::atomic<int>       cons_done    {0};
  std::atomic<bool>      round_over   {false};
  std::atomic<bool>      stop         {false};
  std::atomic<unsigned>  gen          {0};
};

inline bool take_item(Shared* s) {
  int v = s->items.load(std::memory_order_relaxed);
  while(v > 0) {
    if(s->items.compare_exchange_weak(v, v - 1,
         std::memory_order_acq_rel, std::memory_order_relaxed)) {
      return true;
    }
  }
  return false;
}

template <typename F>
bool wait_for_cond(F&& f, milliseconds timeout) {
  const auto dl = steady_clock::now() + timeout;
  for(;;) {
    if(f()) {
      return true;
    }
    if(steady_clock::now() >= dl) {
      return f();
    }
    std::this_thread::sleep_for(microseconds(200));
  }
}

// ---------------------------------------------------------------------------
// consumer: the canonical two-phase event-count wait protocol
// ---------------------------------------------------------------------------
void consumer_main(Shared* s, size_t wid) {

  unsigned rng = 0x9e3779b9u ^ static_cast<unsigned>(wid * 2654435761u + 11u);
  auto rnd = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };

  unsigned my = 1;

  for(;;) {

    // round barrier (does not use the notifier)
    for(;;) {
      if(s->stop.load(std::memory_order_acquire)) {
        return;
      }
      if(s->gen.load(std::memory_order_acquire) == my) {
        break;
      }
      std::this_thread::yield();
    }

    if(static_cast<int>(wid) < s->active_cons.load(std::memory_order_acquire)) {
      for(;;) {

        if(take_item(s)) {
          s->consumed.fetch_add(1, std::memory_order_acq_rel);
          unsigned w = rnd() & 31u;
          for(unsigned i=0; i<w; ++i) {
            cpu_relax();
          }
          continue;
        }

        // ---- phase 1 -----------------------------------------------------
        s->nb->prepare_wait(wid);

        // randomly widen the pre-wait window so that notifications land in
        // every possible phase (pre-waiter counted but not yet committed)
        switch(rnd() & 7u) {
          case 0: std::this_thread::yield();                         break;
          case 1: for(int i=0;i<128;++i) { cpu_relax(); }             break;
          case 2: for(int i=0;i<16;++i)  { cpu_relax(); }             break;
          default:                                                    break;
        }

        // ---- phase 2: re-check the predicate -----------------------------
        if(s->items.load(std::memory_order_acquire) > 0) {
          s->nb->cancel_wait(wid);
          continue;
        }
        if(s->round_over.load(std::memory_order_acquire)) {
          s->nb->cancel_wait(wid);
          break;
        }
        s->nb->commit_wait(wid);   // park until notified
      }
    }

    s->cons_done.fetch_add(1, std::memory_order_acq_rel);
    ++my;
  }
}

// ---------------------------------------------------------------------------
// producer: publish predicate, then notify
// ---------------------------------------------------------------------------
void producer_main(Shared* s, size_t pid) {

  unsigned rng = 0x85ebca6bu ^ static_cast<unsigned>(pid * 2246822519u + 3u);
  auto rnd = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };

  unsigned my = 1;

  for(;;) {

    for(;;) {
      if(s->stop.load(std::memory_order_acquire)) {
        return;
      }
      if(s->gen.load(std::memory_order_acquire) == my) {
        break;
      }
      std::this_thread::yield();
    }

    if(static_cast<int>(pid) < s->active_prods.load(std::memory_order_acquire)) {

      const long long T  = s->target.load(std::memory_order_acquire);
      const int    mode  = s->notify_mode.load(std::memory_order_acquire);

      for(;;) {
        const long long i = s->ticket.fetch_add(1, std::memory_order_relaxed);
        if(i >= T) {
          break;
        }

        const unsigned r = rnd();

        // random think time: sometimes the consumers are still spinning,
        // sometimes they are exactly inside prepare_wait/commit_wait
        const unsigned d = (r >> 3) & 63u;
        for(unsigned k=0; k<d; ++k) {
          cpu_relax();
        }
        if((r & 255u) == 0) {
          std::this_thread::yield();
        }

        // publish the work item ... then notify
        s->items.fetch_add(1, std::memory_order_release);

        int m;
        switch(mode) {
          case 0:  m = 0; break;                                  // notify_one
          case 1:  m = 1; break;                                  // notify_n
          case 2:  m = (((r >> 9) & 1u) ? 0 : 2); break;           // one / all
          default: {
            const unsigned pick = (r >> 9) % 16u;
            m = (pick < 12u) ? 0 : (pick < 15u ? 1 : 2);
          } break;
        }

        switch(m) {
          case 0:  s->nb->notify_one();                       break;
          case 1:  s->nb->notify_n(1 + ((r >> 17) % 3u));     break;
          default: s->nb->notify_all();                       break;
        }

        // occasional bare notification (no item) to stress the wake paths
        if((r & 2047u) == 0) {
          s->nb->notify_one();
        }
      }
    }

    s->prod_done.fetch_add(1, std::memory_order_acq_rel);
    ++my;
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) {
    hw = 4;
  }
  const int NC = static_cast<int>(hw < 4u ? 4u : (hw > 12u ? 12u : hw));
  const int NP = 3;

  tf::NonblockingNotifier nb(static_cast<size_t>(NC));

  Shared s;
  s.nb = &nb;

  std::vector<std::thread> cons, prods;
  cons.reserve(static_cast<size_t>(NC));
  prods.reserve(static_cast<size_t>(NP));
  for(int i=0; i<NC; ++i) {
    cons.emplace_back(consumer_main, &s, static_cast<size_t>(i));
  }
  for(int i=0; i<NP; ++i) {
    prods.emplace_back(producer_main, &s, static_cast<size_t>(i));
  }

  const auto global_deadline = steady_clock::now() + seconds(17);
  const int  max_rounds      = 20000;
  const milliseconds stall_timeout(5000);

  unsigned rng = 0xdeadbeefu;
  auto next_rand = [&rng]() {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
  };

  int rounds_done = 0;

  for(int r=1; r<=max_rounds; ++r) {

    if(steady_clock::now() + milliseconds(1200) > global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    // ---- round configuration --------------------------------------------
    // Most rounds use very few active consumers: with 1-2 consumers a single
    // lost wakeup immediately stalls the whole round instead of being masked
    // by the remaining threads.  Some rounds use all consumers to stress the
    // waiter stack / concurrent pushes and pops.
    int ac;
    switch(next_rand() % 3u) {
      case 0:  ac = 1 + static_cast<int>(next_rand() % 2u); break;
      case 1:  ac = 1 + static_cast<int>(next_rand() %
                      static_cast<unsigned>(std::min(4, NC))); break;
      default: ac = NC; break;
    }
    ac = std::min(ac, NC);
    const int ap = 1 + static_cast<int>(next_rand() % static_cast<unsigned>(NP));
    const long long T = 400 + static_cast<long long>(next_rand() % 1600u);
    const int mode = static_cast<int>(next_rand() % 4u);

    s.items.store(0, std::memory_order_relaxed);
    s.consumed.store(0, std::memory_order_relaxed);
    s.ticket.store(0, std::memory_order_relaxed);
    s.prod_done.store(0, std::memory_order_relaxed);
    s.cons_done.store(0, std::memory_order_relaxed);
    s.round_over.store(false, std::memory_order_relaxed);
    s.target.store(T, std::memory_order_relaxed);
    s.active_cons.store(ac, std::memory_order_relaxed);
    s.active_prods.store(ap, std::memory_order_relaxed);
    s.notify_mode.store(mode, std::memory_order_relaxed);

    if(nb.num_waiters() != 0) {
      fail("committed waiters present before a round started");
    }

    s.gen.store(static_cast<unsigned>(r), std::memory_order_release);

    // ---- wait for all producers to finish publishing ---------------------
    if(!wait_for_cond([&]{ return s.prod_done.load(std::memory_order_acquire) == NP; },
                      stall_timeout)) {
      std::fprintf(stderr, "  (round %d) producers stalled: %d/%d done\n",
                   r, s.prod_done.load(std::memory_order_acquire), NP);
      fail("producers did not finish (notify blocked unexpectedly)");
    }

    // ---- every published item must be consumed ---------------------------
    // A lost wakeup leaves items behind with the consumers parked forever.
    bool ok = wait_for_cond([&]{
      const long long c = s.consumed.load(std::memory_order_acquire);
      if(c > T) {
        return true;    // handled below as an error
      }
      if(nb.num_waiters() > static_cast<size_t>(NC)) {
        return true;    // handled below as an error
      }
      return c == T;
    }, stall_timeout);

    const long long c = s.consumed.load(std::memory_order_acquire);
    if(c > T) {
      std::fprintf(stderr, "  (round %d) consumed %lld > produced %lld\n", r, c, T);
      fail("more items consumed than were produced");
    }
    if(nb.num_waiters() > static_cast<size_t>(NC)) {
      std::fprintf(stderr, "  (round %d) num_waiters=%zu > %d\n",
                   r, nb.num_waiters(), NC);
      fail("inconsistent waiter set (num_waiters exceeds the number of waiters)");
    }
    if(!ok) {
      std::fprintf(stderr,
        "  (round %d, mode %d, consumers %d, producers %d) consumed %lld/%lld, "
        "items left %d, num_waiters=%zu\n",
        r, mode, ac, ap, c, T, s.items.load(std::memory_order_acquire),
        nb.num_waiters());
      fail("lost wakeup: work items remain while all consumers stay parked");
    }

    if(s.items.load(std::memory_order_acquire) != 0) {
      fail("internal test inconsistency: items left after full consumption");
    }

    // ---- close the round: single notify_all must release every waiter ----
    s.round_over.store(true, std::memory_order_release);
    nb.notify_all();

    if(!wait_for_cond([&]{ return s.cons_done.load(std::memory_order_acquire) == NC; },
                      stall_timeout)) {
      std::fprintf(stderr,
        "  (round %d, mode %d) after notify_all: %d/%d consumers returned, "
        "num_waiters=%zu\n",
        r, mode, s.cons_done.load(std::memory_order_acquire), NC, nb.num_waiters());
      fail("lost wakeup: notify_all() failed to release all parked consumers");
    }

    if(nb.num_waiters() != 0) {
      std::fprintf(stderr, "  (round %d) num_waiters=%zu after the round\n",
                   r, nb.num_waiters());
      fail("committed waiters remain after every consumer left the notifier");
    }

    rounds_done = r;
  }

  // ---- shutdown ----------------------------------------------------------
  s.stop.store(true, std::memory_order_release);
  for(auto& t : cons) {
    t.join();
  }
  for(auto& t : prods) {
    t.join();
  }

  if(nb.num_waiters() != 0) {
    fail("committed waiters remain at shutdown");
  }

  std::fprintf(stderr,
    "OK: %d consumers, %d producers, %d rounds, no lost wakeup detected\n",
    NC, NP, rounds_done);

  return 0;
}

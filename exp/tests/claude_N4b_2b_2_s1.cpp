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
namespace {

using Clock = std::chrono::steady_clock;

inline void cpu_relax() {
#if defined(__i386__) || defined(__x86_64__)
  __asm__ __volatile__("pause");
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#else
  std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

inline void spin(unsigned n) {
  for(unsigned i = 0; i < n; ++i) cpu_relax();
}

// poll pred() until true or timeout; poke() is invoked between polls
template <typename Pred, typename Poke>
bool wait_true(Pred pred, std::chrono::milliseconds tmo, Poke poke) {
  const auto deadline = Clock::now() + tmo;
  for(;;) {
    if(pred()) return true;
    if(Clock::now() >= deadline) return pred();
    poke();
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

inline void nopoke() {}

struct Shared {
  std::atomic<int> items    {0};
  std::atomic<int> consumed {0};
  std::atomic<int> done     {0};
  std::atomic<int> exited   {0};
};

constexpr auto kTmo = std::chrono::milliseconds(3000);

} // namespace
// ---------------------------------------------------------------------------

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  unsigned W = hc * 2;              // oversubscribe: preemption widens the window
  if(W < 4)  W = 4;
  if(W > 24) W = 24;

  // Intentionally leaked. ~NonblockingNotifier() asserts the internal state is
  // quiescent; on a buggy implementation that assert would abort() the process
  // instead of letting us report the reason through fail().
  tf::NonblockingNotifier* nf = new tf::NonblockingNotifier(W);

  const auto t0     = Clock::now();
  const auto budget = std::chrono::milliseconds(14000);

  for(int round = 1; round <= 1000000; ++round) {

    if(Clock::now() - t0 > budget) break;

    std::fprintf(stderr, "ROUND %d\n", round);

    // number of participating waiters varies per round: 2 .. W
    const unsigned k = 2u + static_cast<unsigned>(round % static_cast<int>(W - 1));

    unsigned rng = 2654435761u * static_cast<unsigned>(round) + 1u;
    auto next = [&rng]() { rng = rng * 1664525u + 1013904223u; return rng; };

    // ================= phase 0: 1-waiter / 1-notifier ping-pong ==============
    // Highest rate of traversals of the prepare_wait -> recheck -> commit_wait
    // window.  Exactly one notify_one per publish: a single miss stalls forever.
    {
      const int N = 400;
      std::atomic<int> flag {0};
      std::atomic<int> seen {0};

      std::thread waiter([&flag, &seen, nf]() {
        for(int it = 1; it <= 400; ++it) {
          while(flag.load(std::memory_order_seq_cst) < it) {
            nf->prepare_wait(0);
            if(flag.load(std::memory_order_seq_cst) >= it) {
              nf->cancel_wait(0);
              break;
            }
            nf->commit_wait(0);
          }
          seen.store(it, std::memory_order_seq_cst);
        }
      });

      for(int it = 1; it <= N; ++it) {
        unsigned r = next();
        switch((r >> 13) & 3u) {
          case 0:  break;                                    // publish immediately
          case 1:  spin(1u + ((r >> 2) & 127u)); break;      // land inside the window
          case 2:  spin(1u + ((r >> 5) & 1023u)); break;     // land after the park
          default: std::this_thread::yield(); break;
        }
        flag.store(it, std::memory_order_seq_cst);
        nf->notify_one();
      }

      if(!wait_true([&]{ return seen.load(std::memory_order_seq_cst) == N; },
                    kTmo, nopoke)) {
        fail("ping-pong: waiter was never woken after predicate+notify_one "
             "(lost wakeup)");
      }
      waiter.join();
    }

    // ================= phase 1: producer / many consumers ====================
    {
      Shared s;
      const int M = 192;

      std::vector<std::thread> workers;
      workers.reserve(k);
      for(unsigned i = 0; i < k; ++i) {
        workers.emplace_back([&s, nf, i]() {
          for(;;) {
            // try to take one item
            int v = s.items.load(std::memory_order_seq_cst);
            bool got = false;
            while(v > 0) {
              if(s.items.compare_exchange_weak(v, v - 1,
                                               std::memory_order_seq_cst)) {
                got = true;
                break;
              }
            }
            if(got) {
              s.consumed.fetch_add(1, std::memory_order_seq_cst);
              continue;
            }
            if(s.done.load(std::memory_order_seq_cst)) break;

            nf->prepare_wait(i);
            if(s.items.load(std::memory_order_seq_cst) > 0 ||
               s.done.load(std::memory_order_seq_cst)) {
              nf->cancel_wait(i);
              continue;
            }
            nf->commit_wait(i);
          }
          s.exited.fetch_add(1, std::memory_order_seq_cst);
        });
      }

      // exactly one notify_one per published item -- no rescue notifications
      for(int i = 0; i < M; ++i) {
        unsigned r = next();
        switch((r >> 13) & 3u) {
          case 0:  break;                                        // burst
          case 1:  spin(1u + ((r >> 2) & 255u)); break;
          case 2:  std::this_thread::yield(); break;
          default: std::this_thread::sleep_for(
                     std::chrono::microseconds(1 + ((r >> 7) & 31u))); break;
        }
        s.items.fetch_add(1, std::memory_order_seq_cst);
        nf->notify_one();
      }

      if(!wait_true([&]{ return s.consumed.load(std::memory_order_seq_cst) >= M; },
                    kTmo, nopoke)) {
        fail("producer/consumer: items were published and notified but the "
             "consumers never consumed them (lost wakeup)");
      }

      s.done.store(1, std::memory_order_seq_cst);
      nf->notify_all();
      if(!wait_true([&]{ return s.exited.load(std::memory_order_seq_cst) ==
                                static_cast<int>(k); },
                    kTmo, [nf]{ nf->notify_all(); })) {
        fail("shutdown: waiters did not return even under repeated notify_all "
             "(stuck inside the wait protocol)");
      }
      for(auto& t : workers) t.join();
    }

    // ================= phase 2: waiting-set integrity ========================
    // With no notification at all, every committed waiter must actually park;
    // then a single notify_all must release all of them.
    {
      std::atomic<int> woke {0};
      std::atomic<int> wake_flag {0};

      std::vector<std::thread> parkers;
      parkers.reserve(k);
      for(unsigned i = 0; i < k; ++i) {
        parkers.emplace_back([&woke, &wake_flag, nf, i]() {
          nf->prepare_wait(i);
          if(wake_flag.load(std::memory_order_seq_cst)) {
            nf->cancel_wait(i);
          }
          else {
            nf->commit_wait(i);
          }
          woke.fetch_add(1, std::memory_order_seq_cst);
        });
      }

      if(!wait_true([&]{ return nf->num_waiters() == static_cast<size_t>(k); },
                    kTmo, nopoke)) {
        fail("commit_wait did not park: threads never entered the waiting set "
             "although nobody notified them (state corruption / lost wakeup)");
      }

      wake_flag.store(1, std::memory_order_seq_cst);
      nf->notify_all();

      if(!wait_true([&]{ return woke.load(std::memory_order_seq_cst) ==
                                static_cast<int>(k); },
                    kTmo, [nf]{ nf->notify_all(); })) {
        fail("notify_all did not wake all parked waiters (lost wakeup)");
      }
      for(auto& t : parkers) t.join();

      if(nf->num_waiters() != 0) {
        fail("waiting set is not empty after notify_all released every waiter");
      }
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

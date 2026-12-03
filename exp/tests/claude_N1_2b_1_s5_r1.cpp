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

#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <cstdint>

namespace {

using Clock = std::chrono::steady_clock;
Clock::time_point g_start;
int g_round = 0;

double elapsed_s() {
  return std::chrono::duration<double>(Clock::now() - g_start).count();
}

constexpr auto TIMEOUT = std::chrono::seconds(5);

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
  uint64_t next() { uint64_t x = s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; s = x; return x; }
  unsigned pick(unsigned n) { return n ? static_cast<unsigned>(next() % n) : 0u; }
};

void cpu_spin(unsigned n) {
  static thread_local volatile unsigned sink = 0;
  for (unsigned i = 0; i < n; ++i) { sink = sink + 1; }
}

// short, cheap jitter: used inside the pre-waiter window (must not sleep long,
// because a delayed pre-waiter makes other committers spin on ticket order)
void jitter_fast(Rng& r) {
  unsigned k = r.pick(16);
  if (k < 8)  return;
  if (k < 14) { cpu_spin(1u + r.pick(128)); return; }
  std::this_thread::yield();
}

// slightly heavier jitter: used before entering the protocol
void jitter_slow(Rng& r) {
  unsigned k = r.pick(32);
  if (k < 12) return;
  if (k < 24) { cpu_spin(1u + r.pick(400)); return; }
  if (k < 30) { std::this_thread::yield(); return; }
  std::this_thread::sleep_for(std::chrono::microseconds(r.pick(40)));
}

// jitter for the notifying thread: makes the notify land at a random point of
// the waiters' prepare_wait / re-check / commit_wait sequence
void jitter_main(Rng& r) {
  unsigned k = r.pick(8);
  if (k == 0) return;
  if (k <= 5) { cpu_spin(r.pick(600)); return; }
  if (k == 6) { std::this_thread::yield(); return; }
  std::this_thread::sleep_for(std::chrono::microseconds(r.pick(25)));
}

class Barrier {
 public:
  explicit Barrier(unsigned n) : _n(n) {}
  void arrive_and_wait() {
    std::unique_lock<std::mutex> lk(_m);
    unsigned g = _gen;
    if (++_waiting == _n) {
      _waiting = 0;
      ++_gen;
      _cv.notify_all();
    } else {
      _cv.wait(lk, [&] { return _gen != g; });
    }
  }
 private:
  std::mutex _m;
  std::condition_variable _cv;
  unsigned _n;
  unsigned _waiting {0};
  unsigned _gen {0};
};

}  // namespace

int main() {

  g_start = Clock::now();

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;
  // deliberately over-subscribe: preemption widens every race window
  const size_t N = std::min<size_t>(std::max<size_t>(static_cast<size_t>(hc) * 2, 6), 16);

  const uint64_t seed =
    static_cast<uint64_t>(Clock::now().time_since_epoch().count()) * 0x2545F4914F6CDD1Dull + 12345;
  Rng mrng(seed);

  std::fprintf(stderr, "threads=%zu seed=%llu\n", N, (unsigned long long)seed);

  const double T1_END = 7.0;    // phase 1 budget
  const double T2_END = 14.0;   // phase 2 budget
  const double T3_END = 20.0;   // phase 3 budget

  // -------------------------------------------------------------------------
  // Phase 1: mixed racy / quiesced wait-notify rounds.
  //
  //  racy      : threads jitter before prepare_wait and INSIDE the pre-waiter
  //              window; the predicate is published at a random moment and a
  //              single notify is issued.  Invariant that always holds for a
  //              correct implementation: after `pred = true; notify_all()`
  //              every thread must leave the protocol (a pre-waiter either
  //              observes the predicate or observes the advanced epoch).
  //  quiesced  : all threads are committed waiters before the notify, so the
  //              number of wakeups must match the notify exactly.
  // -------------------------------------------------------------------------
  {
    tf::NonblockingNotifier notifier(N);

    std::atomic<int>  woke {0};
    std::atomic<int>  early {0};
    std::atomic<bool> pred {false};
    std::atomic<bool> quit {false};
    std::atomic<bool> racy {false};

    Barrier start(static_cast<unsigned>(N + 1));
    Barrier fin(static_cast<unsigned>(N + 1));

    std::vector<std::thread> ts;
    ts.reserve(N);
    for (size_t i = 0; i < N; ++i) {
      ts.emplace_back([&, i] {
        Rng rng(seed + 0x9E3779B97F4A7C15ull * (i + 1));
        for (;;) {
          start.arrive_and_wait();
          if (quit.load(std::memory_order_relaxed)) return;

          const bool r = racy.load(std::memory_order_relaxed);

          if (r) jitter_slow(rng);

          notifier.prepare_wait(i);

          if (r) jitter_fast(rng);   // <-- the pre-waiter race window

          if (pred.load(std::memory_order_seq_cst)) {
            notifier.cancel_wait(i);
            early.fetch_add(1, std::memory_order_relaxed);
          } else {
            notifier.commit_wait(i);
          }
          woke.fetch_add(1, std::memory_order_acq_rel);
          fin.arrive_and_wait();
        }
      });
    }

    auto wait_count = [&](int target, const char* why) {
      auto dl = Clock::now() + TIMEOUT;
      for (;;) {
        int c = woke.load(std::memory_order_acquire);
        if (c >= target) return;
        if (Clock::now() > dl) {
          std::fprintf(stderr,
                       "  timeout: %d of %d threads woke (round %d, waiters=%zu, early=%d)\n",
                       c, target, g_round, notifier.num_waiters(),
                       early.load(std::memory_order_relaxed));
          fail(why);
        }
        std::this_thread::yield();
      }
    };

    const int INNER = 100;

    while (elapsed_s() < T1_END) {

      std::fprintf(stderr, "ROUND %d\n", g_round);

      for (int it = 0; it < INNER && elapsed_s() < T1_END + 0.5; ++it) {

        woke.store(0, std::memory_order_relaxed);
        early.store(0, std::memory_order_relaxed);
        pred.store(false, std::memory_order_seq_cst);

        const bool r = (mrng.pick(4) != 0);   // 75% racy, 25% quiesced
        racy.store(r, std::memory_order_relaxed);

        start.arrive_and_wait();

        if (!r) {
          // ---------------- quiesced: exact wake counts ----------------
          auto dl = Clock::now() + TIMEOUT;
          for (;;) {
            size_t nw = notifier.num_waiters();
            if (nw == N) break;
            if (Clock::now() > dl) {
              std::fprintf(stderr,
                           "  only %zu of %zu threads became committed waiters (round %d)\n",
                           nw, N, g_round);
              fail("threads never reached the committed waiter state");
            }
            std::this_thread::yield();
          }

          pred.store(true, std::memory_order_seq_cst);

          int expected = 0;
          const unsigned kind = mrng.pick(3);
          if (kind == 0) {
            notifier.notify_all();
            expected = static_cast<int>(N);
          } else if (kind == 1) {
            notifier.notify_one();
            expected = 1;
          } else {
            int k = 1 + static_cast<int>(mrng.pick(static_cast<unsigned>(N) - 1));
            notifier.notify_n(static_cast<size_t>(k));
            expected = k;
          }

          wait_count(expected, "lost wakeup: notified committed waiters did not wake up");

          if (expected < static_cast<int>(N)) {
            auto dl2 = Clock::now() + std::chrono::microseconds(250);
            while (Clock::now() < dl2) {
              int c = woke.load(std::memory_order_acquire);
              if (c > expected) {
                std::fprintf(stderr,
                             "  %d threads woke but only %d were notified (round %d)\n",
                             c, expected, g_round);
                fail("more threads woke up than were notified");
              }
              std::this_thread::yield();
            }
            notifier.notify_all();
            wait_count(static_cast<int>(N),
                       "lost wakeup: notify_all() failed to wake the remaining waiters");
          }
        }
        else {
          // ---------------- racy: notify lands anywhere ----------------
          jitter_main(mrng);
          pred.store(true, std::memory_order_seq_cst);

          const unsigned kind = mrng.pick(3);
          if (kind == 0) {
            notifier.notify_all();
          } else if (kind == 1) {
            notifier.notify_one();
            wait_count(1, "lost wakeup: notify_one() woke nobody");
            notifier.notify_all();
          } else {
            notifier.notify_n(1 + mrng.pick(static_cast<unsigned>(N)));
            wait_count(1, "lost wakeup: notify_n() woke nobody");
            notifier.notify_all();
          }
          // every thread is either a pre-waiter (epoch advanced by notify_all
          // or predicate visible) or a committed waiter (popped by notify_all)
          wait_count(static_cast<int>(N),
                     "lost wakeup: notify_all() did not release every waiter");
        }

        if (notifier.num_waiters() != 0) {
          std::fprintf(stderr, "  num_waiters()=%zu after all threads woke (round %d)\n",
                       notifier.num_waiters(), g_round);
          fail("thread returned from commit_wait while still counted as a waiter");
        }

        fin.arrive_and_wait();
      }

      ++g_round;
    }

    quit.store(true, std::memory_order_relaxed);
    start.arrive_and_wait();
    for (auto& t : ts) t.join();
  }

  // -------------------------------------------------------------------------
  // Phase 2: multiple concurrent producers (CAS contention in the notify
  // loops) against over-subscribed consumers that jitter inside the
  // pre-waiter window.
  // -------------------------------------------------------------------------
  {
    tf::NonblockingNotifier notifier(N);

    std::atomic<long long> items {0};
    std::atomic<long long> consumed {0};
    std::atomic<bool>      stop {false};
    std::atomic<int>       exited {0};

    std::vector<std::thread> cs;
    cs.reserve(N);
    for (size_t i = 0; i < N; ++i) {
      cs.emplace_back([&, i] {
        Rng rng(seed ^ (0xD1B54A32D192ED03ull * (i + 11)));
        for (;;) {
          long long v = items.load(std::memory_order_seq_cst);
          bool got = false;
          while (v > 0) {
            if (items.compare_exchange_weak(v, v - 1,
                                            std::memory_order_seq_cst,
                                            std::memory_order_seq_cst)) {
              got = true;
              break;
            }
          }
          if (got) {
            consumed.fetch_add(1, std::memory_order_release);
            jitter_fast(rng);
            continue;
          }
          if (stop.load(std::memory_order_seq_cst)) break;

          jitter_fast(rng);
          notifier.prepare_wait(i);
          jitter_fast(rng);                      // pre-waiter race window
          if (items.load(std::memory_order_seq_cst) > 0 ||
              stop.load(std::memory_order_seq_cst)) {
            notifier.cancel_wait(i);
            continue;
          }
          notifier.commit_wait(i);
        }
        exited.fetch_add(1, std::memory_order_release);
      });
    }

    const size_t P = 3;
    const int    M = 1500;
    Barrier pgo(static_cast<unsigned>(P + 1));
    Barrier pdone(static_cast<unsigned>(P + 1));
    std::atomic<bool> pquit {false};

    std::vector<std::thread> ps;
    ps.reserve(P);
    for (size_t p = 0; p < P; ++p) {
      ps.emplace_back([&, p] {
        Rng rng(seed ^ (0xA24BAED4963EE407ull * (p + 3)));
        for (;;) {
          pgo.arrive_and_wait();
          if (pquit.load(std::memory_order_relaxed)) return;
          for (int k = 0; k < M; ++k) {
            jitter_fast(rng);
            items.fetch_add(1, std::memory_order_seq_cst);
            switch (rng.pick(4)) {
              case 0:  notifier.notify_one(); break;
              case 1:  notifier.notify_n(1);  break;
              case 2:  notifier.notify_n(1 + rng.pick(static_cast<unsigned>(N))); break;
              default: notifier.notify_all(); break;
            }
          }
          pdone.arrive_and_wait();
        }
      });
    }

    long long target = 0;
    while (elapsed_s() < T2_END) {

      std::fprintf(stderr, "ROUND %d\n", g_round);

      pgo.arrive_and_wait();
      pdone.arrive_and_wait();
      target += static_cast<long long>(P) * M;

      auto dl = Clock::now() + TIMEOUT;
      for (;;) {
        long long c = consumed.load(std::memory_order_acquire);
        if (c >= target) break;
        if (Clock::now() > dl) {
          std::fprintf(stderr,
                       "  consumed=%lld target=%lld pending=%lld waiters=%zu (round %d)\n",
                       c, target, items.load(), notifier.num_waiters(), g_round);
          fail("lost wakeup: consumers stalled while work was pending");
        }
        std::this_thread::yield();
      }
      if (consumed.load(std::memory_order_acquire) > target) {
        fail("consumed more items than were produced");
      }
      ++g_round;
    }

    pquit.store(true, std::memory_order_relaxed);
    pgo.arrive_and_wait();
    for (auto& t : ps) t.join();

    stop.store(true, std::memory_order_seq_cst);
    notifier.notify_all();
    {
      auto dl = Clock::now() + TIMEOUT;
      while (exited.load(std::memory_order_acquire) != static_cast<int>(N)) {
        if (Clock::now() > dl) {
          std::fprintf(stderr, "  %d of %zu threads exited (waiters=%zu)\n",
                       exited.load(), N, notifier.num_waiters());
          fail("lost wakeup: threads stuck parked at shutdown");
        }
        notifier.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    for (auto& t : cs) t.join();
  }

  // -------------------------------------------------------------------------
  // Phase 3: strict one-item / one-notify hand-off.  Nothing can mask a lost
  // wakeup here: the single item must be consumed before the next is pushed.
  // Alternates between "all consumers parked on the stack" and "somebody is
  // mid prepare_wait".
  // -------------------------------------------------------------------------
  {
    tf::NonblockingNotifier notifier(N);

    std::atomic<long long> items {0};
    std::atomic<long long> consumed {0};
    std::atomic<bool>      stop {false};
    std::atomic<int>       exited {0};

    std::vector<std::thread> cs;
    cs.reserve(N);
    for (size_t i = 0; i < N; ++i) {
      cs.emplace_back([&, i] {
        Rng rng(seed ^ (0x8EBC6AF09C88C6E3ull * (i + 7)));
        for (;;) {
          long long v = items.load(std::memory_order_seq_cst);
          bool got = false;
          while (v > 0) {
            if (items.compare_exchange_weak(v, v - 1,
                                            std::memory_order_seq_cst,
                                            std::memory_order_seq_cst)) {
              got = true;
              break;
            }
          }
          if (got) {
            consumed.fetch_add(1, std::memory_order_release);
            continue;
          }
          if (stop.load(std::memory_order_seq_cst)) break;

          notifier.prepare_wait(i);
          jitter_fast(rng);                      // pre-waiter race window
          if (items.load(std::memory_order_seq_cst) > 0 ||
              stop.load(std::memory_order_seq_cst)) {
            notifier.cancel_wait(i);
            continue;
          }
          notifier.commit_wait(i);
        }
        exited.fetch_add(1, std::memory_order_release);
      });
    }

    long long produced = 0;

    while (elapsed_s() < T3_END) {

      std::fprintf(stderr, "ROUND %d\n", g_round);

      for (int k = 0; k < 1000 && elapsed_s() < T3_END + 0.5; ++k) {

        if ((k & 31) == 0) {
          // make sure everybody is a committed waiter (stack-pop path)
          auto dl = Clock::now() + std::chrono::microseconds(400);
          while (Clock::now() < dl && notifier.num_waiters() != N) {
            std::this_thread::yield();
          }
        } else {
          jitter_main(mrng);   // land anywhere in the protocol
        }

        items.fetch_add(1, std::memory_order_seq_cst);
        ++produced;
        switch (mrng.pick(4)) {
          case 0:  notifier.notify_one(); break;
          case 1:  notifier.notify_n(1);  break;
          case 2:  notifier.notify_n(1 + mrng.pick(static_cast<unsigned>(N))); break;
          default: notifier.notify_all(); break;
        }

        auto dl = Clock::now() + TIMEOUT;
        for (;;) {
          long long c = consumed.load(std::memory_order_acquire);
          if (c >= produced) break;
          if (Clock::now() > dl) {
            std::fprintf(stderr,
                         "  handoff stalled: consumed=%lld produced=%lld pending=%lld "
                         "waiters=%zu (round %d, k=%d)\n",
                         c, produced, items.load(), notifier.num_waiters(), g_round, k);
            fail("lost wakeup: single-item handoff stalled");
          }
          std::this_thread::yield();
        }
        if (consumed.load(std::memory_order_acquire) > produced) {
          fail("consumed more items than were produced");
        }
      }
      ++g_round;
    }

    stop.store(true, std::memory_order_seq_cst);
    notifier.notify_all();
    {
      auto dl = Clock::now() + TIMEOUT;
      while (exited.load(std::memory_order_acquire) != static_cast<int>(N)) {
        if (Clock::now() > dl) {
          std::fprintf(stderr, "  %d of %zu threads exited (waiters=%zu)\n",
                       exited.load(), N, notifier.num_waiters());
          fail("lost wakeup: threads stuck parked at shutdown");
        }
        notifier.notify_all();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    }
    for (auto& t : cs) t.join();
  }

  std::fprintf(stderr, "no bug found (%d rounds, %.2fs)\n", g_round, elapsed_s());
  return 0;
}

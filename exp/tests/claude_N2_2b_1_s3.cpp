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
//
// Every round:
//   1. all worker threads run the two-phase wait protocol and are driven all
//      the way into the *committed* waiter state (verified through
//      num_waiters() == N, i.e. every waiter sits parked in Waiter::kWaiting);
//   2. the main thread then issues a notification (notify_all / notify_one /
//      notify_n / a burst of concurrent notify_one calls) and waits for the
//      expected number of wakeups with a hard timeout -- a lost wakeup shows
//      up as a timeout instead of an infinite hang;
//   3. exactly the expected number of threads must wake up: not fewer
//      (lost wakeup) and not more (spurious wakeup / stack corruption).
//      The remaining threads are then drained with notify_all() so that the
//      next round can start from a clean state.
// ---------------------------------------------------------------------------

using namespace std::chrono;

namespace {

struct Ctx {
  tf::NonblockingNotifier* nb {nullptr};
  std::atomic<unsigned>    gen     {0};   // round generation (round number)
  std::atomic<bool>        stop    {false};
  std::atomic<int>         woken   {0};   // wakeups observed in current round
  std::atomic<int>         arrived {0};   // threads done with current round
};

// polls a predicate until it becomes true or the timeout expires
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
    std::this_thread::sleep_for(microseconds(100));
  }
}

void waiter_main(Ctx* c, size_t wid) {

  unsigned my = 1;   // the generation this thread is waiting for

  for(;;) {

    // wait for the main thread to open the round (or to shut us down)
    for(;;) {
      if(c->stop.load(std::memory_order_acquire)) {
        return;
      }
      if(c->gen.load(std::memory_order_acquire) == my) {
        break;
      }
      std::this_thread::yield();
    }

    // vary the order in which waiters push themselves onto the waiter stack
    const unsigned spin = (static_cast<unsigned>(wid) * 2654435761u + my * 40503u) % 48u;
    for(unsigned i=0; i<spin; ++i) {
      std::this_thread::yield();
    }

    // two-phase wait protocol; the predicate is *always* false here, so every
    // thread is guaranteed to become a committed waiter and to park
    c->nb->prepare_wait(wid);
    c->nb->commit_wait(wid);       // returns only when notified

    c->woken.fetch_add(1, std::memory_order_acq_rel);
    c->arrived.fetch_add(1, std::memory_order_acq_rel);

    ++my;
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) {
    hw = 4;
  }
  const int N = static_cast<int>(hw < 4u ? 4u : (hw > 16u ? 16u : hw));

  tf::NonblockingNotifier nb(static_cast<size_t>(N));

  Ctx c;
  c.nb = &nb;

  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(N));
  for(int i=0; i<N; ++i) {
    workers.emplace_back(waiter_main, &c, static_cast<size_t>(i));
  }

  const auto global_deadline = steady_clock::now() + seconds(18);
  const int  max_rounds      = 400;
  const milliseconds wake_timeout(3000);   // a lost wakeup manifests as timeout

  unsigned rng = 0x9e3779b9u;
  auto next_rand = [&rng]() {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
  };

  int rounds_done = 0;

  for(int r=1; r<=max_rounds; ++r) {

    // keep enough head room to shut everything down cleanly
    if(steady_clock::now() + milliseconds(500) > global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);

    c.woken.store(0, std::memory_order_relaxed);
    c.arrived.store(0, std::memory_order_relaxed);

    // open the round
    c.gen.store(static_cast<unsigned>(r), std::memory_order_release);

    // ---- (1) force *all* threads into the committed waiter state ----------
    if(!wait_for_cond([&]{ return static_cast<int>(nb.num_waiters()) == N; },
                      wake_timeout)) {
      fail("timeout: not all threads reached the committed waiter state");
    }

    // nobody may have woken up: no notification has been issued yet
    if(c.woken.load(std::memory_order_acquire) != 0) {
      fail("a committed waiter woke up before any notification was issued");
    }

    // ---- (2) notify ------------------------------------------------------
    const int mode = static_cast<int>(next_rand() % 4u);
    int K = N;   // expected number of wakeups

    switch(mode) {
      case 0:
        K = N;
        nb.notify_all();
      break;

      case 1:
        K = 1;
        nb.notify_one();
      break;

      case 2:
        K = 1 + static_cast<int>(next_rand() % static_cast<unsigned>(N));
        nb.notify_n(static_cast<size_t>(K));
      break;

      default: {
        K = 1 + static_cast<int>(next_rand() % static_cast<unsigned>(N));
        std::atomic<int> go{0};
        std::vector<std::thread> notifiers;
        notifiers.reserve(static_cast<size_t>(K));
        for(int i=0; i<K; ++i) {
          notifiers.emplace_back([&]{
            while(go.load(std::memory_order_acquire) == 0) {
              std::this_thread::yield();
            }
            nb.notify_one();
          });
        }
        go.store(1, std::memory_order_release);
        for(auto& t : notifiers) {
          t.join();
        }
      }
      break;
    }

    // ---- (3) exactly K threads must wake up ------------------------------
    if(!wait_for_cond([&]{ return c.woken.load(std::memory_order_acquire) >= K; },
                      wake_timeout)) {
      std::fprintf(stderr,
        "  (round %d, mode %d) expected %d wakeups, observed %d, num_waiters=%zu\n",
        r, mode, K, c.woken.load(std::memory_order_acquire), nb.num_waiters());
      fail("lost wakeup: fewer threads woke up than were notified");
    }

    if(K < N) {
      // let any bogus extra wakeup materialize
      std::this_thread::sleep_for(milliseconds(10));
      const int w = c.woken.load(std::memory_order_acquire);
      if(w != K) {
        std::fprintf(stderr,
          "  (round %d, mode %d) expected exactly %d wakeups, observed %d\n",
          r, mode, K, w);
        fail("wrong number of wakeups: more threads woke up than were notified");
      }
      const int remaining = static_cast<int>(nb.num_waiters());
      if(remaining != N - K) {
        std::fprintf(stderr,
          "  (round %d, mode %d) expected %d committed waiters left, observed %d\n",
          r, mode, N - K, remaining);
        fail("inconsistent waiter set after a partial notification");
      }
    }

    // ---- drain the remaining waiters so the next round starts clean ------
    nb.notify_all();

    if(!wait_for_cond([&]{ return c.woken.load(std::memory_order_acquire) >= N; },
                      wake_timeout)) {
      std::fprintf(stderr,
        "  (round %d, mode %d) after notify_all: observed %d/%d wakeups, num_waiters=%zu\n",
        r, mode, c.woken.load(std::memory_order_acquire), N, nb.num_waiters());
      fail("lost wakeup: notify_all() failed to wake all committed waiters");
    }

    if(!wait_for_cond([&]{ return c.arrived.load(std::memory_order_acquire) >= N; },
                      wake_timeout)) {
      fail("timeout: not all threads completed the round");
    }

    const int w = c.woken.load(std::memory_order_acquire);
    if(w != N) {
      std::fprintf(stderr, "  (round %d) total wakeups %d, expected %d\n", r, w, N);
      fail("wrong total number of wakeups in a round");
    }

    if(nb.num_waiters() != 0) {
      fail("committed waiters remain after all threads were notified");
    }

    rounds_done = r;
  }

  // ---- shutdown ---------------------------------------------------------
  c.stop.store(true, std::memory_order_release);
  for(auto& t : workers) {
    t.join();
  }

  std::fprintf(stderr, "OK: %d threads, %d rounds, no lost wakeup detected\n",
               N, rounds_done);
  return 0;
}

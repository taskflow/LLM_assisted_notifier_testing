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
#include <cstddef>

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
using clk = std::chrono::steady_clock;

static inline double secs_since(clk::time_point t0) {
  return std::chrono::duration<double>(clk::now() - t0).count();
}

static inline void burn(int n) { for (volatile int i = 0; i < n; ++i) { } }

static constexpr int MAXW = 8;          // notifier slots / waiter threads

namespace {

struct Ctx {
  tf::AtomicNotifier*   ec{nullptr};
  std::atomic<uint64_t> gen{0};         // bumped by the driver to start a round-trip
  std::atomic<int>      K{1};           // how many waiters take part in this generation
  std::atomic<int>      parked{0};      // waiters that passed prepare_wait()
  std::atomic<int>      acked{0};       // waiters that returned from commit_wait()
  std::atomic<int>      stop{0};
};

Ctx g;                                   // trivially destructible
std::atomic<int> hog_stop{0};

// wait until a >= want, bounded
bool await_ge(std::atomic<int>& a, int want, double sec) {
  if (a.load(std::memory_order_acquire) >= want) return true;
  auto t0 = clk::now();
  int s = 0;
  for (;;) {
    if (a.load(std::memory_order_acquire) >= want) return true;
    if (++s < 1024) std::this_thread::yield();
    else            std::this_thread::sleep_for(std::chrono::microseconds(50));
    if (secs_since(t0) > sec) return a.load(std::memory_order_acquire) >= want;
  }
}

// ---------------------------------------------------------------------------
// persistent waiter threads: they always take the slow path (predicate false),
// so they really park inside commit_wait().
// ---------------------------------------------------------------------------
void waiter_main(int id) {
  uint64_t seen = 0;
  const bool fast = (id < 2);            // two low-latency waiters, rest poll softly
  while (g.stop.load(std::memory_order_acquire) == 0) {
    uint64_t cur = g.gen.load(std::memory_order_acquire);
    if (cur == seen) {
      if (fast) std::this_thread::yield();
      else      std::this_thread::sleep_for(std::chrono::microseconds(40));
      continue;
    }
    seen = cur;
    if (id >= g.K.load(std::memory_order_acquire)) continue;   // not my generation

    g.ec->prepare_wait(static_cast<size_t>(id));
    g.parked.fetch_add(1, std::memory_order_release);          // driver may notify now
    g.ec->commit_wait(static_cast<size_t>(id));                // must not sleep forever
    g.acked.fetch_add(1, std::memory_order_release);
  }
}

// ---------------------------------------------------------------------------
// CPU pressure: makes the notifier thread get preempted at the futex-wake
// syscall boundary, which is exactly the window the bug lives in.
// ---------------------------------------------------------------------------
void hog_main(int id) {
  volatile unsigned long long x = 0;
  while (hog_stop.load(std::memory_order_relaxed) == 0) {
    for (int i = 0; i < 40000; ++i) x = x + static_cast<unsigned>(i);
    if (id & 1) std::this_thread::sleep_for(
                  std::chrono::microseconds(40 + (id * 29) % 260));   // wake-ups -> reschedules
    else        std::this_thread::yield();
  }
}

// delay between "waiter is in the protocol" and the notification
void arm_delay(unsigned p) {
  switch (p % 8) {
    case 0:  break;                                                           // pure race
    case 1:  burn(20);   break;
    case 2:  burn(120);  break;
    case 3:  burn(600);  break;
    case 4:  std::this_thread::sleep_for(std::chrono::microseconds(10));  break;
    case 5:  std::this_thread::sleep_for(std::chrono::microseconds(40));  break;
    case 6:  std::this_thread::sleep_for(std::chrono::microseconds(120)); break;
    default: std::this_thread::sleep_for(std::chrono::microseconds(300)); break; // deep sleep
  }
}

// ---------------------------------------------------------------------------
// one attempt: K waiters park, then K single notifications; the j-th
// notify_one() must release at least one more waiter.
// ---------------------------------------------------------------------------
void attempt(int K, unsigned prof) {
  g.parked.store(0, std::memory_order_relaxed);
  g.acked.store(0, std::memory_order_relaxed);
  g.K.store(K, std::memory_order_release);
  g.gen.fetch_add(1, std::memory_order_acq_rel);

  if (!await_ge(g.parked, K, 5.0)) {
    fail("waiters never entered the prepare_wait/commit_wait protocol");
  }

  arm_delay(prof);

  for (int j = 1; j <= K; ++j) {
    g.ec->notify_one();                 // the only wake-up in flight
    if (await_ge(g.acked, j, 3.0)) continue;

    // Nobody woke up within 3 s although a notification was issued while the
    // waiter count was non-zero.  Try to repair it with the (correctly
    // ordered) notify_all so that we can report the diagnosis.
    bool rescued = false;
    auto t0 = clk::now();
    while (secs_since(t0) < 2.0) {
      g.ec->notify_all();
      if (await_ge(g.acked, j, 0.02)) { rescued = true; break; }
    }
    std::fprintf(stderr,
                 "K=%d step=%d acked=%d waiters=%zu rescued_by_notify_all=%d\n",
                 K, j, g.acked.load(), g.ec->num_waiters(), rescued ? 1 : 0);
    if (rescued) {
      fail("notify_one() released no parked waiter: the futex wake-up is "
           "issued before the epoch is published, so a thread that parks "
           "between the wake and the epoch bump sleeps forever (lost wakeup)");
    }
    fail("parked waiter never returned from commit_wait, even after repeated "
         "notify_all()");
  }

  if (g.ec->num_waiters() != 0) {
    fail("non-zero waiter count although every waiter returned from commit_wait");
  }
}

} // namespace

// ---------------------------------------------------------------------------

int main() {
  g.ec = new tf::AtomicNotifier(MAXW);   // leaked on purpose (dtor asserts on waiters)

  std::vector<std::thread> waiters, hogs;
  for (int i = 0; i < MAXW; ++i) waiters.emplace_back(waiter_main, i);

  unsigned hc = std::thread::hardware_concurrency();
  if (hc == 0) hc = 4;
  int nh = static_cast<int>(hc);
  if (nh < 2)  nh = 2;
  if (nh > 16) nh = 16;
  for (int i = 0; i < nh; ++i) hogs.emplace_back(hog_main, i);

  const auto start = clk::now();
  const double LIMIT = 12.0;
  unsigned prof = 0;
  int round = 0;

  while (secs_since(start) < LIMIT) {
    std::fprintf(stderr, "ROUND %d\n", round);

    // single waiter: every lost wake-up is observable, no masking possible
    for (int i = 0; i < 300 && secs_since(start) < LIMIT; ++i) attempt(1, prof++);
    // several parked waiters: more threads become runnable on the wake, which
    // makes the notifier much more likely to be preempted before the CAS
    for (int i = 0; i <  60 && secs_since(start) < LIMIT; ++i) attempt(4, prof++);
    for (int i = 0; i <  20 && secs_since(start) < LIMIT; ++i) attempt(MAXW, prof++);

    if (g.ec->num_waiters() != 0) {
      fail("non-zero waiter count at the end of a round");
    }
    ++round;
  }

  g.stop.store(1, std::memory_order_release);
  for (int i = 0; i < 20; ++i) {
    g.ec->notify_all();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  for (auto& t : waiters) t.join();
  hog_stop.store(1, std::memory_order_relaxed);
  for (auto& t : hogs) t.join();

  if (g.ec->num_waiters() != 0) fail("non-zero waiter count at end of test");

  std::fprintf(stderr, "no bug found after %d rounds\n", round);
  return 0;
}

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
#include <new>
#include <algorithm>

// ---------------------------------------------------------------------------
// Rationale
// ---------------------------------------------------------------------------
// notify_one() must bump the epoch *and then* wake the futex.  If the wake is
// issued before the epoch CAS, a thread that parks itself in _state.wait()
// after the wake but before the CAS is never woken again -> lost wakeup.
//
// To expose that we need, at the instant notify_one() runs:
//   * a waiter that is genuinely blocked (or about to block) in commit_wait(),
//   * the notifier to stall between the wake and the CAS long enough for the
//     waiter to get past libstdc++'s pre-block spin phase.
//
// Therefore:
//   * a strict ping-pong: the notifier only notifies *after* the waiter has
//     registered (so a correct implementation can never lose the waiter), and
//     it waits a randomized 0..40 us first, so the waiter is usually already
//     parked inside the futex;
//   * exactly ONE notify_one()/notify_n(1) per registered waiter (no repeated
//     notifications that would paper over a lost wake);
//   * persistent threads -> ~10^4..10^5 attempts per second per pair instead
//     of ~300/s total;
//   * CPU hog threads to oversubscribe the machine, so the notifier really
//     does get descheduled inside the [wake, CAS] window (a preemption on
//     syscall exit lands exactly there);
//   * the notifier objects are placed at addresses that hash to different
//     libstdc++ proxy-wait buckets, so a notification on one object cannot
//     accidentally rescue a lost waiter of another object.
// ---------------------------------------------------------------------------

namespace {

using clk = std::chrono::steady_clock;

inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

inline void spin_us(unsigned us) {
  if(us == 0) return;
  const auto end = clk::now() + std::chrono::microseconds(us);
  while(clk::now() < end) cpu_relax();
}

constexpr int MAXP = 4;

struct alignas(128) Pair {
  tf::AtomicNotifier*             ec{nullptr};
  std::atomic<int>                phase{0};   // 0 idle, 1 registered, 2 notified
  std::atomic<unsigned>           notified{0};
  std::atomic<unsigned>           wdone{0};
  std::atomic<unsigned long long> iters{0};
  unsigned long long              rng{0};
  char                            pad[32]{};
};

Pair                            g_pairs[MAXP];
std::atomic<bool>               g_stop{false};
std::atomic<int>                g_finished{0};
std::atomic<unsigned long long> g_sink{0};

inline unsigned long long xs(unsigned long long& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

// ---------------------------------------------------------------------------
// waiter: register, announce, block.  A single notify_one() issued *after*
// prepare_wait() must always get us out of commit_wait().
// ---------------------------------------------------------------------------
void waiter_fn(Pair* p) {

  while(!g_stop.load(std::memory_order_relaxed)) {

    p->notified.store(0, std::memory_order_seq_cst);

    p->ec->prepare_wait(0);

    // from here on the notifier is allowed to fire exactly one notification
    p->phase.store(1, std::memory_order_release);

    p->ec->commit_wait(0);

    // commit_wait() returned => the epoch moved => a notify_* ran, and every
    // notify_* in this test publishes 'notified' (seq_cst) before notifying.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if(p->notified.load(std::memory_order_relaxed) == 0) {
      fail("commit_wait returned although no notification had been issued");
    }

    while(p->phase.load(std::memory_order_acquire) != 2) cpu_relax();

    p->iters.fetch_add(1, std::memory_order_relaxed);
    p->phase.store(0, std::memory_order_release);
  }

  p->wdone.store(1, std::memory_order_release);
  g_finished.fetch_add(1, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// notifier: wait for the waiter to be registered, idle a randomized few
// microseconds (so the waiter is already parked in the kernel), notify once.
// ---------------------------------------------------------------------------
void notifier_fn(Pair* p) {

  unsigned long long s = p->rng;

  for(;;) {

    if(p->phase.load(std::memory_order_acquire) == 1) {
      const unsigned long long r = xs(s);
      spin_us(unsigned(r % 40u));                 // 0..39 us
      p->notified.store(1, std::memory_order_seq_cst);
      if(r & 0x10000ull) {
        p->ec->notify_n(1);                       // size()==2 -> notify_one path
      }
      else {
        p->ec->notify_one();
      }
      p->phase.store(2, std::memory_order_release);
      continue;
    }

    // leave only once the waiter is definitely gone, otherwise we could strand
    // a waiter that registered just after we observed g_stop (false positive)
    if(p->wdone.load(std::memory_order_acquire)) {
      if(p->phase.load(std::memory_order_acquire) == 1) continue;
      break;
    }

    cpu_relax();
  }

  g_finished.fetch_add(1, std::memory_order_release);
}

// CPU load, so that the notifier really gets preempted inside notify_one()
void hog_fn() {
  unsigned long long x = 1;
  while(!g_stop.load(std::memory_order_relaxed)) {
    for(int i = 0; i < 4000; ++i) {
      x = x * 6364136223846793005ull + 1442695040888963407ull;
    }
  }
  g_sink.fetch_add(x, std::memory_order_relaxed);
  g_finished.fetch_add(1, std::memory_order_release);
}

} // namespace

int main() {

  // place the notifiers so that &_state differs in bits [2..5] -> distinct
  // libstdc++ proxy-wait buckets (no cross-object rescue of a lost waiter)
  static alignas(64) unsigned char storage[MAXP][192];

  for(int i = 0; i < MAXP; ++i) {
    g_pairs[i].ec  = new (storage[i] + size_t(i) * 16) tf::AtomicNotifier(2);
    g_pairs[i].rng = 0x9E3779B97F4A7C15ull + 0x9E37ull * (unsigned(i) + 1);
  }

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;

  const int P = (hw >= 6) ? 4 : 2;                 // waiter/notifier pairs
  const int H = int(std::min(hw, 8u));             // hog threads
  const int total = 2 * P + H;

  const auto t0     = clk::now();
  const auto budget = std::chrono::milliseconds(17000);

  int round = 0;
  unsigned long long grand = 0;

  while(clk::now() - t0 < budget) {

    ++round;
    std::fprintf(stderr, "ROUND %d\n", round);

    g_stop.store(false, std::memory_order_relaxed);
    g_finished.store(0, std::memory_order_relaxed);
    for(int i = 0; i < P; ++i) {
      g_pairs[i].phase.store(0, std::memory_order_relaxed);
      g_pairs[i].notified.store(0, std::memory_order_relaxed);
      g_pairs[i].wdone.store(0, std::memory_order_relaxed);
      g_pairs[i].iters.store(0, std::memory_order_relaxed);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);

    std::vector<std::thread> th;
    th.reserve(size_t(total));
    for(int i = 0; i < P; ++i) {
      th.emplace_back(waiter_fn,   &g_pairs[i]);
      th.emplace_back(notifier_fn, &g_pairs[i]);
    }
    for(int i = 0; i < H; ++i) {
      th.emplace_back(hog_fn);
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    g_stop.store(true, std::memory_order_release);

    // bounded shutdown: a waiter stuck in commit_wait never finishes
    const auto deadline = clk::now() + std::chrono::milliseconds(3000);
    while(g_finished.load(std::memory_order_acquire) < total) {
      if(clk::now() > deadline) {
        for(int i = 0; i < P; ++i) {
          if(g_pairs[i].wdone.load(std::memory_order_acquire) == 0 &&
             g_pairs[i].phase.load(std::memory_order_acquire) == 2) {
            fail("lost wakeup: waiter still blocked in commit_wait although "
                 "notify_one was issued after it had registered");
          }
        }
        fail("a thread never made progress (suspected lost wakeup in commit_wait)");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    for(auto& t : th) t.join();

    for(int i = 0; i < P; ++i) {
      if(g_pairs[i].ec->num_waiters() != 0) {
        fail("waiter count did not return to zero after all waiters completed");
      }
      grand += g_pairs[i].iters.load(std::memory_order_relaxed);
    }
  }

  std::fprintf(stderr, "no bug found; rounds=%d wait/notify cycles=%llu\n",
               round, grand);
  return 0;
}

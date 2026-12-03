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
// Stress test for lost wakeups in tf::AtomicNotifier
//
//   Part A ("committed rendezvous"): N threads are driven into the *committed*
//           waiter state (prepare_wait done, waiter count == N, sleeping inside
//           commit_wait).  Only then does the main thread notify.  We then
//           require that *exactly* N threads return from commit_wait within a
//           timeout; a timeout is a lost wakeup / deadlock.
//
//   Part B ("Dekker ping-pong"): a single producer (main) and a single waiter
//           exercise the documented protocol
//                producer:  predicate = true;  notify_one();
//                waiter  :  prepare_wait(); if(predicate) cancel_wait();
//                           else commit_wait();
//           with a *relaxed* predicate, i.e. relying entirely on the
//           sequentially-consistent fences the notifier promises.  Every
//           produced item must be consumed within a timeout, otherwise the
//           wakeup was lost.
// ---------------------------------------------------------------------------

namespace {

using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::microseconds;
using std::chrono::seconds;

char g_msg[256];

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  __asm__ __volatile__("yield");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// ------------------------- Part A ------------------------------------------

struct RendezvousTest {
  tf::AtomicNotifier notifier;
  std::atomic<unsigned> prepared{0};
  std::atomic<unsigned> woken{0};
  std::atomic<bool>     go{false};
  explicit RendezvousTest(size_t n) : notifier(n) {}
};

void run_committed_wakeup_test(size_t N, int mode, unsigned round) {

  RendezvousTest t(N);

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t i=0; i<N; ++i) {
    threads.emplace_back([&t, i]{
      while(!t.go.load(std::memory_order_acquire)) {
        cpu_pause();
      }
      t.notifier.prepare_wait(i);
      t.prepared.fetch_add(1, std::memory_order_release);
      t.notifier.commit_wait(i);                       // must block until notified
      t.woken.fetch_add(1, std::memory_order_release);
    });
  }

  t.go.store(true, std::memory_order_release);

  // (1) force every thread into the committed waiter state ------------------
  auto t0 = Clock::now();
  while(t.prepared.load(std::memory_order_acquire) != N) {
    if(Clock::now() - t0 > seconds(4)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %u: only %u of %zu threads reached prepare_wait() within 4s",
        round, t.prepared.load(std::memory_order_acquire), N);
      fail(g_msg);
    }
    std::this_thread::sleep_for(microseconds(100));
  }

  if(t.notifier.num_waiters() != N) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %u: num_waiters()==%zu after %zu prepare_wait() calls",
      round, t.notifier.num_waiters(), N);
    fail(g_msg);
  }

  // give them time to actually go to sleep inside commit_wait
  std::this_thread::sleep_for(milliseconds(5));

  if(t.woken.load(std::memory_order_acquire) != 0) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %u: %u thread(s) returned from commit_wait() although nothing "
      "was notified yet", round, t.woken.load(std::memory_order_acquire));
    fail(g_msg);
  }
  if(t.notifier.num_waiters() != N) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %u: waiter count changed (%zu != %zu) without any notification",
      round, t.notifier.num_waiters(), N);
    fail(g_msg);
  }

  // (2) notify --------------------------------------------------------------
  switch(mode) {
    case 0:  t.notifier.notify_all();   break;
    case 1:  t.notifier.notify_n(N);    break;
    default: for(size_t k=0; k<N; ++k) { t.notifier.notify_one(); } break;
  }

  // (3) exactly N threads must wake up, with a timeout to catch deadlock ----
  t0 = Clock::now();
  for(;;) {
    unsigned w = t.woken.load(std::memory_order_acquire);
    if(w == N) break;
    if(w > N) {                       // impossible, but check anyway
      std::snprintf(g_msg, sizeof(g_msg),
        "round %u: %u wakeups for %zu waiters (mode %d)", round, w, N, mode);
      fail(g_msg);
    }
    if(Clock::now() - t0 > seconds(4)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %u: LOST WAKEUP - only %u of %zu committed waiters woke up "
        "within 4s (notify mode %d, num_waiters()==%zu)",
        round, w, N, mode, t.notifier.num_waiters());
      fail(g_msg);
    }
    std::this_thread::sleep_for(microseconds(200));
  }

  for(auto& th : threads) th.join();

  if(t.notifier.num_waiters() != 0) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %u: num_waiters()==%zu after every waiter returned",
      round, t.notifier.num_waiters());
    fail(g_msg);
  }
}

// ------------------------- Part B ------------------------------------------

struct RaceTest {
  tf::AtomicNotifier notifier{1};
  std::atomic<int>   predicate{0};
  std::atomic<bool>  stop{false};
  std::atomic<bool>  inside_commit{false};
  std::atomic<bool>  exited{false};
  std::atomic<unsigned long long> consumed{0};
};

void race_worker(RaceTest* t) {
  for(;;) {
    if(t->predicate.load(std::memory_order_relaxed)) {
      t->predicate.store(0, std::memory_order_relaxed);
      t->consumed.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    if(t->stop.load(std::memory_order_relaxed)) {
      break;
    }
    t->notifier.prepare_wait(0);
    if(t->predicate.load(std::memory_order_relaxed) ||
       t->stop.load(std::memory_order_relaxed)) {
      t->notifier.cancel_wait(0);
      continue;
    }
    t->inside_commit.store(true, std::memory_order_relaxed);
    t->notifier.commit_wait(0);
    t->inside_commit.store(false, std::memory_order_relaxed);
  }
  t->exited.store(true, std::memory_order_release);
}

unsigned long long run_race_test(milliseconds budget, unsigned round) {

  RaceTest t;
  std::thread w(race_worker, &t);

  unsigned long long produced = 0;
  const auto begin = Clock::now();

  while(Clock::now() - begin < budget) {
    for(int b=0; b<64; ++b) {

      // jitter so the producer/waiter alignment keeps drifting
      unsigned j = static_cast<unsigned>(produced % 97ull);
      for(unsigned k=0; k<j; ++k) cpu_pause();

      // documented protocol: set the predicate, then notify
      t.predicate.store(1, std::memory_order_relaxed);
      t.notifier.notify_one();
      ++produced;

      // wait (with timeout) for the item to be consumed
      auto t0 = Clock::now();
      unsigned spins = 0;
      while(t.predicate.load(std::memory_order_relaxed) != 0) {
        cpu_pause();
        if(++spins >= 8192) {
          spins = 0;
          if(Clock::now() - t0 > seconds(2)) {
            if(t.inside_commit.load(std::memory_order_relaxed)) {
              std::snprintf(g_msg, sizeof(g_msg),
                "round %u: LOST WAKEUP - waiter is still blocked inside "
                "commit_wait() 2s after the predicate was set and "
                "notify_one() was called (num_waiters()==%zu)",
                round, t.notifier.num_waiters());
            }
            else {
              std::snprintf(g_msg, sizeof(g_msg),
                "round %u: waiter did not observe the predicate within 2s "
                "after notify_one() (lost wakeup or livelock)", round);
            }
            fail(g_msg);
          }
          std::this_thread::yield();
        }
      }
    }
  }

  // shutdown: keep notifying (notify_all) until the waiter really left
  t.stop.store(true, std::memory_order_relaxed);
  auto t0 = Clock::now();
  while(!t.exited.load(std::memory_order_acquire)) {
    t.notifier.notify_all();
    if(Clock::now() - t0 > seconds(4)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %u: waiter thread did not exit within 4s of stop + "
        "notify_all() (num_waiters()==%zu)", round, t.notifier.num_waiters());
      fail(g_msg);
    }
    std::this_thread::sleep_for(microseconds(200));
  }
  w.join();

  if(t.consumed.load(std::memory_order_relaxed) != produced) {
    std::snprintf(g_msg, sizeof(g_msg),
      "round %u: produced %llu items but only %llu were consumed",
      round, produced, t.consumed.load(std::memory_order_relaxed));
    fail(g_msg);
  }

  return produced;
}

} // namespace

int main() {

  size_t hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;
  size_t N = hc;
  if(N < 4) N = 4;
  if(N > 8) N = 8;

  const auto start    = Clock::now();
  const auto deadline = start + milliseconds(16500);

  unsigned round = 0;
  unsigned long long handshakes = 0;

  while(Clock::now() < deadline && round < 1000000u) {
    ++round;
    std::fprintf(stderr, "ROUND %u\n", round);

    // (A) exact-wakeup test on fully committed waiters
    run_committed_wakeup_test(N, static_cast<int>(round % 3u), round);

    // (B) racy producer/waiter ping-pong
    handshakes += run_race_test(milliseconds(100), round);
  }

  std::fprintf(stderr,
    "no bug found: %u rounds, %llu handshakes, %zu waiters/round\n",
    round, handshakes, N);

  return 0;
}

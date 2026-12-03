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
// Stress test for lost wakeups in tf::NonblockingNotifier.
//
// Every round:
//   1. all worker threads are driven into the *committed* waiter state
//      (verified with num_waiters() == N, so nobody is left in pre-wait),
//   2. exactly one notification operation is issued (notify_one / notify_n /
//      notify_all / repeated notify_one),
//   3. the main thread waits, with a timeout, for exactly the expected number
//      of threads to come back from commit_wait().  A timeout means a lost
//      wakeup (deadlock); more wakeups than expected means an over-notify bug.
//   4. the remaining waiters are released with notify_all() (again with a
//      timeout) so the round can be repeated.
// ---------------------------------------------------------------------------

namespace {

constexpr uint64_t kExit = ~0ull;

std::atomic<uint64_t> g_gen{kExit - 1};  // round the workers should execute
std::atomic<int>      g_woken{0};        // threads returned from commit_wait

char g_msg[256];

template <typename F>
bool wait_for(F&& f, int ms) {
  auto t0 = std::chrono::steady_clock::now();
  int spins = 0;
  while(!f()) {
    if(std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(ms)) {
      return false;
    }
    if(++spins < 512) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
  return true;
}

void worker(tf::NonblockingNotifier* nf, size_t wid) {
  uint64_t myround = 0;
  for(;;) {
    // Wait until the main thread opens our round (or asks us to quit).
    int spins = 0;
    for(;;) {
      uint64_t g = g_gen.load(std::memory_order_acquire);
      if(g == kExit) {
        return;
      }
      if(g == myround) {
        break;
      }
      if(++spins < 512) {
        std::this_thread::yield();
      }
      else {
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    }

    // Two-phase wait protocol; the predicate is unconditionally false here so
    // that every thread is guaranteed to become a committed waiter.
    nf->prepare_wait(wid);
    nf->commit_wait(wid);

    g_woken.fetch_add(1, std::memory_order_acq_rel);
    ++myround;
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  size_t N = hw < 4 ? 4u : (hw > 8u ? 8u : hw);

  tf::NonblockingNotifier nf(N);

  g_woken.store(0, std::memory_order_relaxed);
  g_gen.store(kExit - 1, std::memory_order_release);   // no round open yet

  std::vector<std::thread> threads;
  threads.reserve(N);
  for(size_t i = 0; i < N; ++i) {
    threads.emplace_back(worker, &nf, i);
  }

  const auto   t_start    = std::chrono::steady_clock::now();
  const auto   budget     = std::chrono::seconds(14);
  const int    TIMEOUT_MS = 4000;
  const uint64_t MAX_ROUNDS = 4000;

  uint64_t rng = 0x9e3779b97f4a7c15ull;

  for(uint64_t r = 0; r < MAX_ROUNDS; ++r) {

    if(std::chrono::steady_clock::now() - t_start > budget) {
      break;
    }

    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)r);

    g_woken.store(0, std::memory_order_relaxed);
    g_gen.store(r, std::memory_order_release);

    // ---- 1. force every thread into the committed waiter state -------------
    if(!wait_for([&]{ return nf.num_waiters() == N; }, TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "timeout waiting for all %zu threads to become committed waiters "
        "(num_waiters=%zu, woken=%d)", N, nf.num_waiters(),
        g_woken.load(std::memory_order_relaxed));
      fail(g_msg);
    }

    if(g_woken.load(std::memory_order_acquire) != 0) {
      fail("a thread returned from commit_wait() before any notification");
    }

    // ---- 2. issue exactly one notification pattern -------------------------
    rng = rng * 6364136223846793005ull + 1442695040888963407ull;
    unsigned mode = (unsigned)((rng >> 33) % 4u);
    size_t expect = 0;

    switch(mode) {
      case 0: {
        nf.notify_one();
        expect = 1;
      } break;
      case 1: {
        size_t k = 1 + (size_t)((rng >> 17) % (N - 1));   // 1 .. N-1
        nf.notify_n(k);
        expect = k;
      } break;
      case 2: {
        nf.notify_all();
        expect = N;
      } break;
      default: {
        size_t k = 1 + (size_t)((rng >> 11) % N);         // 1 .. N
        for(size_t i = 0; i < k; ++i) {
          nf.notify_one();
        }
        expect = k;
      } break;
    }

    // ---- 3. exactly `expect` threads must wake up --------------------------
    if(!wait_for([&]{
         return (size_t)g_woken.load(std::memory_order_acquire) >= expect;
       }, TIMEOUT_MS)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "lost wakeup: round %llu mode %u expected %zu wakeups but only %d "
        "thread(s) woke within the timeout (num_waiters=%zu)",
        (unsigned long long)r, mode, expect,
        g_woken.load(std::memory_order_relaxed), nf.num_waiters());
      fail(g_msg);
    }

    // let any spurious/extra wakeup show up
    std::this_thread::sleep_for(std::chrono::milliseconds(2));

    size_t got = (size_t)g_woken.load(std::memory_order_acquire);
    if(got != expect) {
      std::snprintf(g_msg, sizeof(g_msg),
        "over-notification: round %llu mode %u expected exactly %zu wakeups "
        "but %zu threads woke up", (unsigned long long)r, mode, expect, got);
      fail(g_msg);
    }

    size_t remaining = nf.num_waiters();
    if(remaining != N - expect) {
      std::snprintf(g_msg, sizeof(g_msg),
        "inconsistent waiter set: round %llu mode %u expected %zu committed "
        "waiters left but num_waiters()=%zu (woken=%zu)",
        (unsigned long long)r, mode, N - expect, remaining, got);
      fail(g_msg);
    }

    // ---- 4. release the rest so the round can be repeated ------------------
    if(expect < N) {
      nf.notify_all();
      if(!wait_for([&]{
           return (size_t)g_woken.load(std::memory_order_acquire) == N;
         }, TIMEOUT_MS)) {
        std::snprintf(g_msg, sizeof(g_msg),
          "lost wakeup on notify_all(): round %llu only %d of %zu threads "
          "woke (num_waiters=%zu)", (unsigned long long)r,
          g_woken.load(std::memory_order_relaxed), N, nf.num_waiters());
        fail(g_msg);
      }
    }

    if((size_t)g_woken.load(std::memory_order_acquire) != N) {
      fail("wrong total number of wakeups at the end of a round");
    }

    // notifying with no waiter around must be a cheap no-op
    if((r & 7u) == 0u) {
      nf.notify_one();
      nf.notify_n(1);
    }
  }

  // ---- shutdown ------------------------------------------------------------
  g_gen.store(kExit, std::memory_order_release);
  for(auto& t : threads) {
    t.join();
  }

  if(nf.num_waiters() != 0) {
    fail("waiters still registered after all threads finished");
  }

  std::fprintf(stderr, "OK\n");
  return 0;
}

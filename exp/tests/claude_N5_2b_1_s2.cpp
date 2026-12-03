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
// Structure of one round:
//   1. all worker threads are released and each performs
//        prepare_wait(wid) -> (predicate false) -> commit_wait(wid)
//      the main thread polls num_waiters() until *every* thread is a
//      committed (parked) waiter.  Only then does it touch the predicate.
//   2. the main thread publishes the predicate and notifies exactly k
//      waiters (via notify_n, repeated notify_one, several concurrent
//      notifier threads, or notify_all).
//   3. it then checks that *exactly* k threads left commit_wait -- no more
//      (spurious/duplicated wakeup) and no fewer (lost wakeup).  Every wait
//      is bounded by a timeout so a lost wakeup shows up as a reported
//      failure instead of a hang.
//   4. the remaining N-k parked waiters are released with notify_all() and
//      must all wake up, again under a timeout.
// ---------------------------------------------------------------------------

namespace {

using Clock = std::chrono::steady_clock;

// A single expired timeout terminates the program (fail() exits), so the
// worst-case wall time is TOTAL_BUDGET + ROUND_TIMEOUT + small overhead.
constexpr std::chrono::milliseconds ROUND_TIMEOUT{5000};
constexpr std::chrono::milliseconds TOTAL_BUDGET{15000};
constexpr unsigned long long       MAX_ROUNDS = 3000;

size_t                      NW = 0;          // number of worker threads
tf::NonblockingNotifier*    g_notifier = nullptr;

std::atomic<uint64_t> g_gen{0};        // round generation (round start signal)
std::atomic<int>      g_woken{0};      // #threads that returned from the wait
std::atomic<int>      g_predicate{0};  // the user-level wait predicate
std::atomic<bool>     g_stop{false};

inline uint64_t xorshift(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

inline void spin(unsigned n) {
  for (volatile unsigned i = 0; i < n; ++i) { }
}

// Bounded busy/sleep wait for a condition. Returns false on timeout.
template <typename F>
bool wait_until_true(F&& f) {
  auto start = Clock::now();
  unsigned spins = 0;
  while (!f()) {
    if (Clock::now() - start > ROUND_TIMEOUT) {
      return false;
    }
    if (++spins < 512) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
  return true;
}

void worker(size_t wid) {
  uint64_t r    = 1;
  uint64_t seed = 0x9E3779B97F4A7C15ull * (wid + 1) + 0x1234567ull;

  for (;;) {
    // ---- wait for the beginning of round r -------------------------------
    uint64_t g = g_gen.load(std::memory_order_acquire);
    while (g < r) {
      g_gen.wait(g, std::memory_order_relaxed);
      g = g_gen.load(std::memory_order_acquire);
    }
    if (g_stop.load(std::memory_order_acquire)) {
      return;
    }

    // ---- jitter so that the waiters enter the stack in varying orders ----
    spin(static_cast<unsigned>(xorshift(seed) & 0x7F));

    // ---- two phase wait protocol -----------------------------------------
    g_notifier->prepare_wait(wid);
    if (g_predicate.load(std::memory_order_seq_cst)) {
      // Cannot happen in this test: the main thread only sets the predicate
      // after every thread is already a committed waiter.  Handled anyway so
      // that the protocol is used exactly as documented.
      g_notifier->cancel_wait(wid);
    }
    else {
      g_notifier->commit_wait(wid);
    }

    g_woken.fetch_add(1, std::memory_order_acq_rel);
    ++r;
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  NW = hw < 4 ? 4u : (hw > 16 ? 16u : hw);

  tf::NonblockingNotifier notifier(NW);
  g_notifier = &notifier;

  std::vector<std::thread> workers;
  workers.reserve(NW);
  for (size_t i = 0; i < NW; ++i) {
    workers.emplace_back(worker, i);
  }

  uint64_t rng = 88172645463325252ull ^ static_cast<uint64_t>(NW);
  unsigned long long round = 0;
  auto t0 = Clock::now();

  while (round < MAX_ROUNDS && (Clock::now() - t0) < TOTAL_BUDGET) {

    ++round;
    std::fprintf(stderr, "ROUND %llu\n", round);

    g_woken.store(0, std::memory_order_relaxed);
    g_predicate.store(0, std::memory_order_seq_cst);

    // ---- (1) release the workers and force them all into commit_wait -----
    g_gen.store(round, std::memory_order_release);
    g_gen.notify_all();

    if (!wait_until_true([&] { return notifier.num_waiters() == NW; })) {
      fail("timeout: not every thread reached the committed waiter state "
           "(a thread was lost or returned from commit_wait spuriously)");
    }
    if (g_woken.load(std::memory_order_acquire) != 0) {
      fail("a thread returned from commit_wait before any notification "
           "was issued");
    }

    // ---- choose how many waiters to wake and how ------------------------
    const size_t mode = static_cast<size_t>(xorshift(rng) % 4);
    size_t k = (mode == 3) ? NW
                           : static_cast<size_t>(1 + (xorshift(rng) % NW));
    if (k > NW) k = NW;

    // ---- (2) publish the predicate, then notify --------------------------
    g_predicate.store(1, std::memory_order_seq_cst);

    switch (mode) {
      case 0:
        notifier.notify_n(k);
        break;

      case 1:
        for (size_t i = 0; i < k; ++i) {
          notifier.notify_one();
        }
        break;

      case 2: {   // several notifier threads racing on the waiter stack
        size_t T = (k < 4) ? k : 4;
        std::vector<std::thread> notifiers;
        notifiers.reserve(T);
        for (size_t t = 0; t < T; ++t) {
          size_t cnt = k / T + ((t < (k % T)) ? 1u : 0u);
          notifiers.emplace_back([&notifier, cnt] {
            for (size_t i = 0; i < cnt; ++i) {
              notifier.notify_one();
            }
          });
        }
        for (auto& t : notifiers) t.join();
        break;
      }

      default:
        notifier.notify_all();
        k = NW;
        break;
    }

    // ---- (3) exactly k waiters must have been taken off the wait set -----
    {
      size_t remaining = notifier.num_waiters();
      if (remaining != NW - k) {
        std::fprintf(stderr,
          "  (expected %zu committed waiters left, observed %zu; k=%zu, "
          "N=%zu, mode=%zu)\n", NW - k, remaining, k, NW, mode);
        fail("wrong number of waiters removed from the waiting set by notify");
      }
    }

    if (!wait_until_true([&] {
          return static_cast<size_t>(g_woken.load(std::memory_order_acquire)) >= k;
        })) {
      std::fprintf(stderr,
        "  (k=%zu, N=%zu, mode=%zu, woken=%d)\n",
        k, NW, mode, g_woken.load());
      fail("lost wakeup: fewer threads woke up than were notified");
    }

    // give any extra (illegal) wakeup a chance to show up
    std::this_thread::sleep_for(std::chrono::microseconds(200));

    if (static_cast<size_t>(g_woken.load(std::memory_order_acquire)) != k) {
      std::fprintf(stderr,
        "  (k=%zu, N=%zu, mode=%zu, woken=%d)\n",
        k, NW, mode, g_woken.load());
      fail("too many threads woke up for the number of notifications issued");
    }

    // ---- (4) release the still-parked waiters ----------------------------
    if (k < NW) {
      notifier.notify_all();
      if (!wait_until_true([&] {
            return static_cast<size_t>(g_woken.load(std::memory_order_acquire)) == NW;
          })) {
        std::fprintf(stderr,
          "  (k=%zu, N=%zu, mode=%zu, woken=%d, still waiting=%zu)\n",
          k, NW, mode, g_woken.load(), notifier.num_waiters());
        fail("lost wakeup: notify_all() failed to wake every committed waiter");
      }
    }

    if (static_cast<size_t>(g_woken.load(std::memory_order_acquire)) != NW) {
      fail("unexpected wakeup count at the end of the round");
    }
    if (notifier.num_waiters() != 0) {
      fail("a waiter is still flagged as waiting after all threads woke up");
    }
  }

  // ---- teardown ----------------------------------------------------------
  g_stop.store(true, std::memory_order_release);
  g_gen.store(round + 1, std::memory_order_release);
  g_gen.notify_all();
  for (auto& t : workers) {
    t.join();
  }

  std::fprintf(stderr, "no bug found after %llu rounds (%zu threads)\n",
               round, NW);
  return 0;
}

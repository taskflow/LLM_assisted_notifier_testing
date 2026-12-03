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
// Racy stress test for tf::NonblockingNotifier.
//
// Unlike a quiescing test, nothing here waits for all threads to become
// committed waiters before notifying.  Consumers are permanently cycling
// through the two-phase protocol
//
//     try_take -> prepare_wait -> (jitter) -> try_take -> cancel_wait
//                                                      \-> commit_wait
//
// while several producer threads publish items and notify at the same time.
// This keeps the *pre-waiter* window (the PREWAITER_MASK branches of
// notify_one/notify_n/notify_all, the epoch/ticket loop of commit_wait and
// cancel_wait, and the seq_cst fence of prepare_wait) wide open and under
// constant attack.
//
// Correctness oracle (valid for any correct notifier):
//   every produced item is published *before* a notification is issued, and
//   every consumer re-checks the predicate after prepare_wait.  Hence it is
//   impossible for items to remain pending forever: either a waiter is woken
//   or a thread about to park sees the item.  So, after the producers of a
//   round are done, the item queue *must* drain, and afterwards every
//   consumer *must* end up back in the committed waiting set.
// ---------------------------------------------------------------------------

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::chrono::milliseconds PROD_TIMEOUT{2000};
constexpr std::chrono::milliseconds DRAIN_TIMEOUT{2500};
constexpr std::chrono::milliseconds QUIESCE_TIMEOUT{2000};
constexpr std::chrono::milliseconds EXIT_TIMEOUT{1500};
constexpr std::chrono::milliseconds TOTAL_BUDGET{14000};
constexpr unsigned long long        MAX_ROUNDS = 1000000ull;

size_t NC = 0;    // number of consumer threads (== notifier size)
size_t NP = 0;    // number of producer threads

tf::NonblockingNotifier* g_notifier = nullptr;

std::atomic<long long>          g_items{0};      // the wait predicate
std::atomic<unsigned long long> g_consumed{0};
std::atomic<unsigned long long> g_round{0};
std::atomic<unsigned>           g_prod_done{0};
std::atomic<bool>               g_stop{false};   // stop consumers
std::atomic<bool>               g_pstop{false};  // stop producers
std::atomic<unsigned>           g_exited{0};
std::atomic<unsigned>           g_per{48};       // items / producer / subround
std::atomic<unsigned>           g_sub{1};        // subrounds per round

inline uint64_t xorshift(uint64_t& s) {
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return s;
}

inline void spin(unsigned n) {
  for (volatile unsigned i = 0; i < n; ++i) { }
}

template <typename F>
bool wait_until(std::chrono::milliseconds tmo, F&& f) {
  auto s = Clock::now();
  unsigned n = 0;
  while (!f()) {
    if (Clock::now() - s > tmo) {
      return false;
    }
    if (++n < 64) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
  return true;
}

inline bool try_take() {
  long long v = g_items.load(std::memory_order_acquire);
  while (v > 0) {
    if (g_items.compare_exchange_weak(v, v - 1,
                                      std::memory_order_acq_rel,
                                      std::memory_order_acquire)) {
      return true;
    }
  }
  return false;
}

// ---------------------------------------------------------------------------
void consumer(size_t wid) {

  uint64_t seed = 0x9E3779B97F4A7C15ull * (wid + 1) + 0xABCDEF01ull;

  for (;;) {

    if (try_take()) {
      g_consumed.fetch_add(1, std::memory_order_acq_rel);
      if ((xorshift(seed) & 0x7) == 0) {
        spin(static_cast<unsigned>(xorshift(seed) & 0x1F));
      }
      continue;
    }

    if (g_stop.load(std::memory_order_acquire)) {
      break;
    }

    // ---- phase 1 ---------------------------------------------------------
    g_notifier->prepare_wait(wid);

    // Keep the pre-wait window open for a random amount of time so that
    // concurrent notifications land on a *pre-waiter* rather than on a
    // committed waiter.
    switch (xorshift(seed) & 0x7) {
      case 0:  std::this_thread::yield();                            break;
      case 1:  spin(static_cast<unsigned>(xorshift(seed) & 0x1FF));  break;
      case 2:  spin(static_cast<unsigned>(xorshift(seed) & 0x3F));   break;
      default: break;                                                 // no delay
    }

    // ---- phase 2: re-check the predicate ---------------------------------
    if (try_take()) {
      g_notifier->cancel_wait(wid);
      g_consumed.fetch_add(1, std::memory_order_acq_rel);
      continue;
    }

    if (g_stop.load(std::memory_order_acquire)) {
      g_notifier->cancel_wait(wid);
      break;
    }

    // Occasionally bail out of the protocol without parking.  This is legal
    // (the thread re-checks the predicate again before it finally parks) and
    // exercises the cancel_wait()/epoch-ticket path, which a quiescing test
    // never reaches.
    if ((xorshift(seed) & 0xF) == 0) {
      g_notifier->cancel_wait(wid);
      continue;
    }

    g_notifier->commit_wait(wid);
  }

  g_exited.fetch_add(1, std::memory_order_acq_rel);
}

// ---------------------------------------------------------------------------
void produce_burst(uint64_t& seed, unsigned per) {
  unsigned remaining = per;
  while (remaining) {
    unsigned c = 1u + static_cast<unsigned>(xorshift(seed) % 4u);
    if (c > remaining) c = remaining;
    remaining -= c;

    // publish first ...
    g_items.fetch_add(static_cast<long long>(c), std::memory_order_release);

    // ... then notify (over-notification is allowed: extra wakeups simply
    // make a consumer re-check and park again)
    switch (xorshift(seed) & 0x3) {
      case 0:
        for (unsigned i = 0; i < c; ++i) g_notifier->notify_one();
        break;
      case 1:
        g_notifier->notify_n(c);
        break;
      case 2:
        g_notifier->notify_n(c + static_cast<size_t>(xorshift(seed) % 3u));
        break;
      default:
        g_notifier->notify_all();
        break;
    }

    switch (xorshift(seed) & 0x7) {
      case 0:  std::this_thread::yield();                           break;
      case 1:  spin(static_cast<unsigned>(xorshift(seed) & 0x7F));  break;
      default: spin(static_cast<unsigned>(xorshift(seed) & 0xF));   break;
    }
  }
}

void producer(size_t pid) {
  uint64_t r    = 1;
  uint64_t seed = 0xD1B54A32D192ED03ull * (pid + 3) + 0x5DEECE66Dull;

  for (;;) {
    unsigned long long g = g_round.load(std::memory_order_acquire);
    while (g < r) {
      g_round.wait(g, std::memory_order_relaxed);
      g = g_round.load(std::memory_order_acquire);
    }
    if (g_pstop.load(std::memory_order_acquire)) {
      return;
    }

    const unsigned per = g_per.load(std::memory_order_relaxed);
    const unsigned sub = g_sub.load(std::memory_order_relaxed);
    for (unsigned s = 0; s < sub; ++s) {
      produce_burst(seed, per);
    }

    g_prod_done.fetch_add(1, std::memory_order_release);
    ++r;
  }
}

} // namespace

// ---------------------------------------------------------------------------
int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;

  // oversubscribe on purpose: preemption inside the pre-wait window is what
  // makes the notifier/waiter races observable
  NC = static_cast<size_t>(hw) * 2;
  if (NC < 8)  NC = 8;
  if (NC > 32) NC = 32;
  NP = 4;

  tf::NonblockingNotifier notifier(NC);
  g_notifier = &notifier;

  std::vector<std::thread> consumers;
  std::vector<std::thread> producers;
  consumers.reserve(NC);
  producers.reserve(NP);
  for (size_t i = 0; i < NC; ++i) consumers.emplace_back(consumer, i);
  for (size_t i = 0; i < NP; ++i) producers.emplace_back(producer, i);

  unsigned long long expected = 0;
  unsigned long long round    = 0;
  auto t0 = Clock::now();

  while (round < MAX_ROUNDS && (Clock::now() - t0) < TOTAL_BUDGET) {

    ++round;
    std::fprintf(stderr, "ROUND %llu\n", round);

    auto rt0 = Clock::now();

    const unsigned per = g_per.load(std::memory_order_relaxed);
    const unsigned sub = g_sub.load(std::memory_order_relaxed);
    expected += static_cast<unsigned long long>(NP) * per * sub;

    g_prod_done.store(0, std::memory_order_relaxed);
    g_round.store(round, std::memory_order_release);
    g_round.notify_all();

    // (a) the notifying side must never get stuck in its CAS loops
    if (!wait_until(PROD_TIMEOUT, [&] {
          return g_prod_done.load(std::memory_order_acquire) == NP;
        })) {
      std::fprintf(stderr,
        "  (producers done=%u/%zu, pending items=%lld, waiters=%zu/%zu)\n",
        g_prod_done.load(), NP, g_items.load(), notifier.num_waiters(), NC);
      fail("a notifying thread never returned from "
           "notify_one()/notify_n()/notify_all()");
    }

    // (b) every published item must eventually be picked up: if consumers
    //     stay parked while work is pending, a wakeup was lost
    if (!wait_until(DRAIN_TIMEOUT, [&] {
          return g_consumed.load(std::memory_order_acquire) >= expected;
        })) {
      std::fprintf(stderr,
        "  (consumed=%llu, expected=%llu, pending items=%lld, "
        "committed waiters=%zu/%zu)\n",
        g_consumed.load(), expected, g_items.load(),
        notifier.num_waiters(), NC);
      fail("lost wakeup: produced items were never consumed although every "
           "publication was followed by a notification");
    }

    if (g_consumed.load(std::memory_order_acquire) != expected) {
      fail("more items were consumed than were produced (counter corruption)");
    }
    if (g_items.load(std::memory_order_acquire) != 0) {
      fail("item counter is non-zero after a full drain");
    }

    // (c) with no work left, every consumer must find its way back into the
    //     committed waiting set; a thread stuck in the epoch/ticket loop or
    //     permanently parked shows up here
    if (!wait_until(QUIESCE_TIMEOUT, [&] {
          return notifier.num_waiters() == NC;
        })) {
      std::fprintf(stderr,
        "  (committed waiters=%zu/%zu, pending items=%lld, consumed=%llu)\n",
        notifier.num_waiters(), NC, g_items.load(), g_consumed.load());
      fail("a consumer never returned to the waiting set: it is stuck inside "
           "the wait protocol or was woken and lost");
    }

    // adapt the amount of work per round so the time budget is well used
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                Clock::now() - rt0).count();
    if (ms < 2 && sub < 32) {
      g_sub.store(sub * 2, std::memory_order_relaxed);
    }
    else if (ms > 8 && sub > 1) {
      g_sub.store(sub / 2, std::memory_order_relaxed);
    }
  }

  // ---- teardown ----------------------------------------------------------
  g_pstop.store(true, std::memory_order_release);
  g_round.store(round + 1, std::memory_order_release);
  g_round.notify_all();
  for (auto& t : producers) t.join();

  g_stop.store(true, std::memory_order_release);
  {
    auto s0 = Clock::now();
    while (g_exited.load(std::memory_order_acquire) != NC) {
      notifier.notify_all();
      if (Clock::now() - s0 > EXIT_TIMEOUT) {
        std::fprintf(stderr, "  (exited=%u/%zu, committed waiters=%zu)\n",
                     g_exited.load(), NC, notifier.num_waiters());
        fail("lost wakeup at shutdown: notify_all() failed to release every "
             "parked consumer");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  for (auto& t : consumers) t.join();

  if (notifier.num_waiters() != 0) {
    fail("a waiter is still flagged as waiting after all threads exited");
  }

  std::fprintf(stderr,
    "no bug found after %llu rounds (%zu consumers, %zu producers, "
    "%llu items)\n", round, NC, NP, g_consumed.load());
  return 0;
}

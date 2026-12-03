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
#include <cstring>

namespace {

using clk  = std::chrono::steady_clock;
using msec = std::chrono::milliseconds;

char g_msg[768];

template <typename Pred>
bool wait_until(Pred pred, msec tmo) {
  const auto deadline = clk::now() + tmo;
  unsigned spins = 0;
  for (;;) {
    if (pred()) return true;
    if (clk::now() >= deadline) return pred();      // one last chance
    if (++spins < 128) std::this_thread::yield();
    else std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

inline void backoff(unsigned& s) {
  if (++s < 512) std::this_thread::yield();
  else std::this_thread::sleep_for(std::chrono::microseconds(50));
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if (hw == 0) hw = 4;
  const unsigned NT  = (hw < 8u) ? 8u : ((hw > 16u) ? 16u : hw);   // waiter threads
  const unsigned NTF = (NT / 2u < 2u) ? 2u : (NT / 2u);            // notifier threads (< NT)

  tf::NonblockingNotifier notifier(NT);

  // round gates for the waiter threads
  std::atomic<uint64_t> g1{0}, g2{0}, g3{0};
  // predicates
  std::atomic<uint64_t> p1{0}, p2{0}, p3{0};
  // gates for the notifier threads
  std::atomic<uint64_t> arm2{0}, fire2{0}, arm3{0};
  // counters
  std::atomic<unsigned> w1{0}, w2{0}, d3{0}, armed{0}, nd2{0}, nd3{0};
  std::atomic<bool>     stop{false};

  std::vector<std::thread> waiters, notifiers;
  waiters.reserve(NT);
  notifiers.reserve(NTF);

  // ------------------------------------------------------------------ waiters
  for (unsigned t = 0; t < NT; ++t) {
    waiters.emplace_back([&, wid = static_cast<size_t>(t)] {
      for (uint64_t r = 1; ; ++r) {

        unsigned s = 0;
        while (g1.load(std::memory_order_acquire) < r) {
          if (stop.load(std::memory_order_acquire)) return;
          backoff(s);
        }
        if (stop.load(std::memory_order_acquire)) return;

        // ---- phase 1: become a committed waiter, wait for notify_n(k) ----
        notifier.prepare_wait(wid);
        if (p1.load(std::memory_order_seq_cst) >= r) notifier.cancel_wait(wid);
        else                                         notifier.commit_wait(wid);
        w1.fetch_add(1, std::memory_order_release);

        s = 0;
        while (g2.load(std::memory_order_acquire) < r) backoff(s);

        // ---- phase 2: committed waiter again, concurrent notify_n(1) -----
        notifier.prepare_wait(wid);
        if (p2.load(std::memory_order_seq_cst) >= r) notifier.cancel_wait(wid);
        else                                         notifier.commit_wait(wid);
        w2.fetch_add(1, std::memory_order_release);

        s = 0;
        while (g3.load(std::memory_order_acquire) < r) backoff(s);

        // ---- phase 3: canonical racy wait loop ---------------------------
        while (p3.load(std::memory_order_seq_cst) < r) {
          notifier.prepare_wait(wid);
          if (p3.load(std::memory_order_seq_cst) >= r) {
            notifier.cancel_wait(wid);
            break;
          }
          notifier.commit_wait(wid);
        }
        d3.fetch_add(1, std::memory_order_release);
      }
    });
  }

  // ---------------------------------------------------------------- notifiers
  for (unsigned t = 0; t < NTF; ++t) {
    notifiers.emplace_back([&] {
      for (uint64_t r = 1; ; ++r) {

        unsigned s = 0;
        while (arm2.load(std::memory_order_acquire) < r) {
          if (stop.load(std::memory_order_acquire)) return;
          backoff(s);
        }
        if (stop.load(std::memory_order_acquire)) return;

        armed.fetch_add(1, std::memory_order_release);

        // tight spin so that all notifier threads fire at (nearly) the same
        // instant -> maximal CAS contention inside notify_n()
        for (uint64_t i = 0; fire2.load(std::memory_order_acquire) < r; ++i) {
          if ((i & 0xFFFFFu) == 0xFFFFFu) {
            if (stop.load(std::memory_order_acquire)) return;
            std::this_thread::yield();
          }
        }
        notifier.notify_n(1);
        nd2.fetch_add(1, std::memory_order_release);

        // phase 3: add contention while the waiters run the racy loop
        s = 0;
        while (arm3.load(std::memory_order_acquire) < r) backoff(s);
        for (unsigned i = 0; i < 32u; ++i) notifier.notify_n(1);
        nd3.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto     t0     = clk::now();
  const auto     budget = std::chrono::seconds(12);
  const msec     TMO{2000};
  const uint64_t ROUNDS = 2000;

  for (uint64_t r = 1; r <= ROUNDS; ++r) {

    std::fprintf(stderr, "ROUND %llu\n", static_cast<unsigned long long>(r));

    // =====================================================================
    // Phase 1: NT committed waiters, one notify_n(k) with 2 <= k <= NT-1
    // =====================================================================
    w1.store(0, std::memory_order_relaxed);
    g1.store(r, std::memory_order_release);

    if (!wait_until([&] { return notifier.num_waiters() == NT; }, TMO)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: only %zu of %u threads reached the committed waiter state "
        "(deadlock in prepare_wait/commit_wait)",
        (unsigned long long)r, notifier.num_waiters(), NT);
      fail(g_msg);
    }
    if (w1.load(std::memory_order_acquire) != 0u) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: %u thread(s) left the wait before any notification was sent",
        (unsigned long long)r, w1.load(std::memory_order_acquire));
      fail(g_msg);
    }

    const unsigned k = 2u + static_cast<unsigned>((r - 1) % (NT - 2u));  // [2, NT-1]

    p1.store(r, std::memory_order_seq_cst);
    notifier.notify_n(k);

    if (!wait_until([&] { return w1.load(std::memory_order_acquire) >= k; }, TMO)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: LOST WAKEUP - notify_n(%u) woke only %u of %u parked "
        "committed waiters (%zu still parked out of %u)",
        (unsigned long long)r, k, w1.load(std::memory_order_acquire), k,
        notifier.num_waiters(), NT);
      fail(g_msg);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(300));
    {
      const unsigned got = w1.load(std::memory_order_acquire);
      if (got != k) {
        std::snprintf(g_msg, sizeof(g_msg),
          "round %llu: notify_n(%u) woke %u threads, expected exactly %u",
          (unsigned long long)r, k, got, k);
        fail(g_msg);
      }
      const size_t rem = notifier.num_waiters();
      if (rem != static_cast<size_t>(NT - k)) {
        std::snprintf(g_msg, sizeof(g_msg),
          "round %llu: after notify_n(%u) there are %zu committed waiters, expected %u",
          (unsigned long long)r, k, rem, NT - k);
        fail(g_msg);
      }
    }

    notifier.notify_all();
    if (!wait_until([&] { return w1.load(std::memory_order_acquire) == NT; }, TMO)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: LOST WAKEUP - only %u of %u waiters woke after "
        "notify_n(%u) + notify_all (%zu still parked)",
        (unsigned long long)r, w1.load(std::memory_order_acquire), NT, k,
        notifier.num_waiters());
      fail(g_msg);
    }
    if (notifier.num_waiters() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: %zu waiter(s) still committed after every thread woke up",
        (unsigned long long)r, notifier.num_waiters());
      fail(g_msg);
    }

    // =====================================================================
    // Phase 2: NT committed waiters, NTF simultaneous notify_n(1) calls
    // =====================================================================
    w2.store(0, std::memory_order_relaxed);
    armed.store(0, std::memory_order_relaxed);
    nd2.store(0, std::memory_order_relaxed);
    g2.store(r, std::memory_order_release);

    if (!wait_until([&] { return notifier.num_waiters() == NT; }, TMO)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu (phase 2): only %zu of %u threads became committed waiters",
        (unsigned long long)r, notifier.num_waiters(), NT);
      fail(g_msg);
    }
    if (w2.load(std::memory_order_acquire) != 0u) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu (phase 2): %u thread(s) woke before any notification",
        (unsigned long long)r, w2.load(std::memory_order_acquire));
      fail(g_msg);
    }

    p2.store(r, std::memory_order_seq_cst);
    arm2.store(r, std::memory_order_release);

    if (!wait_until([&] { return armed.load(std::memory_order_acquire) == NTF; }, TMO)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu (phase 2): only %u of %u notifier threads armed",
        (unsigned long long)r, armed.load(std::memory_order_acquire), NTF);
      fail(g_msg);
    }
    fire2.store(r, std::memory_order_release);   // all of them fire at once

    if (!wait_until([&] { return nd2.load(std::memory_order_acquire) == NTF; }, TMO)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu (phase 2): only %u of %u notify_n(1) calls returned",
        (unsigned long long)r, nd2.load(std::memory_order_acquire), NTF);
      fail(g_msg);
    }
    if (!wait_until([&] { return w2.load(std::memory_order_acquire) >= NTF; }, TMO)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: LOST WAKEUP - %u concurrent notify_n(1) calls woke only %u of "
        "%u committed waiters (%zu still parked); a notification was dropped on a "
        "failed compare-exchange",
        (unsigned long long)r, NTF, w2.load(std::memory_order_acquire), NTF,
        notifier.num_waiters());
      fail(g_msg);
    }
    std::this_thread::sleep_for(std::chrono::microseconds(300));
    {
      const unsigned got = w2.load(std::memory_order_acquire);
      if (got != NTF) {
        std::snprintf(g_msg, sizeof(g_msg),
          "round %llu: %u concurrent notify_n(1) calls woke %u threads, expected exactly %u",
          (unsigned long long)r, NTF, got, NTF);
        fail(g_msg);
      }
    }

    notifier.notify_all();
    if (!wait_until([&] { return w2.load(std::memory_order_acquire) == NT; }, TMO)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: LOST WAKEUP (phase 2) - only %u of %u waiters woke after "
        "notify_all (%zu still parked)",
        (unsigned long long)r, w2.load(std::memory_order_acquire), NT,
        notifier.num_waiters());
      fail(g_msg);
    }
    if (notifier.num_waiters() != 0) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu (phase 2): %zu waiter(s) still committed after all woke up",
        (unsigned long long)r, notifier.num_waiters());
      fail(g_msg);
    }

    // =====================================================================
    // Phase 3: racy window + concurrent notify_n(1) spam
    // =====================================================================
    d3.store(0, std::memory_order_relaxed);
    nd3.store(0, std::memory_order_relaxed);
    g3.store(r, std::memory_order_release);
    arm3.store(r, std::memory_order_release);

    const unsigned dly = static_cast<unsigned>(r % 13);
    for (unsigned i = 0; i < dly; ++i) std::this_thread::yield();
    if ((r % 17) == 0) std::this_thread::sleep_for(std::chrono::microseconds(50));

    p3.store(r, std::memory_order_seq_cst);
    notifier.notify_all();

    if (!wait_until([&] { return d3.load(std::memory_order_acquire) == NT; }, TMO)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: LOST WAKEUP (racy phase) - only %u of %u threads observed the "
        "predicate after notify_all; %zu still parked",
        (unsigned long long)r, d3.load(std::memory_order_acquire), NT,
        notifier.num_waiters());
      fail(g_msg);
    }
    if (!wait_until([&] { return nd3.load(std::memory_order_acquire) == NTF; }, TMO)) {
      std::snprintf(g_msg, sizeof(g_msg),
        "round %llu: only %u of %u notifier threads finished the racy phase",
        (unsigned long long)r, nd3.load(std::memory_order_acquire), NTF);
      fail(g_msg);
    }

    if (clk::now() - t0 > budget) {
      std::fprintf(stderr, "time budget reached after round %llu\n",
                   static_cast<unsigned long long>(r));
      break;
    }
  }

  stop.store(true, std::memory_order_release);
  g1.fetch_add(1, std::memory_order_release);
  arm2.fetch_add(1, std::memory_order_release);
  for (auto& t : waiters)   t.join();
  for (auto& t : notifiers) t.join();

  if (notifier.num_waiters() != 0) {
    std::snprintf(g_msg, sizeof(g_msg),
      "shutdown: %zu waiter(s) still marked as committed", notifier.num_waiters());
    fail(g_msg);
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

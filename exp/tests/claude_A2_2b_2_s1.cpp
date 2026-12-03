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
// Test: lost-wakeup hunt for AtomicNotifier::notify_one()
// ---------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>
#include <cstring>

using clk = std::chrono::steady_clock;

static constexpr int      ATTEMPTS_PER_ROUND = 100;
static constexpr int      RUN_SECONDS        = 16;   // attempt phase budget
static constexpr int      CONFIRM_MS_1       = 500;  // first suspicion window
static constexpr int      CONFIRM_MS_2       = 1000; // re-confirmation window

static std::atomic<bool>     g_stop{false};
static std::atomic<bool>     g_fail{false};
static std::atomic<uint64_t> g_round{0};
static std::atomic<uint64_t> g_done{0};
static char                  g_reason[512];

// short, non-elidable delay (nanosecond granularity, thread-local, no sharing)
static inline void tiny_spin(unsigned n) {
  volatile unsigned v = 0;
  for(unsigned i = 0; i < n; ++i) v = v + 1u;
}

static inline uint64_t xorshift(uint64_t& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

// One independent producer/consumer pair with its own notifier.
struct alignas(128) Group {
  tf::AtomicNotifier   ec{2};                 // slot 0 = the single consumer
  alignas(128) std::atomic<int>      token{0};    // the user predicate
  alignas(128) std::atomic<uint64_t> consumed{0};
  alignas(128) std::atomic<int>      quit{0};
  alignas(128) std::atomic<int>      exited{0};
  alignas(128) std::atomic<uint64_t> attempts{0};
  char pad[128];
};

// --------------------------- consumer ---------------------------------------
// Canonical notifier usage: check predicate, prepare_wait, re-check, commit.
static void consumer_fn(Group* g) {
  for(;;) {
    if(g->token.exchange(0, std::memory_order_seq_cst) != 0) {
      g->consumed.fetch_add(1, std::memory_order_seq_cst);
      continue;
    }
    if(g->quit.load(std::memory_order_seq_cst)) break;

    g->ec.prepare_wait(0);
    if(g->token.load(std::memory_order_seq_cst) != 0 ||
       g->quit.load(std::memory_order_seq_cst)) {
      g->ec.cancel_wait(0);
      continue;
    }
    g->ec.commit_wait(0);
  }
  g->exited.store(1, std::memory_order_seq_cst);
}

// --------------------------- producer ---------------------------------------
static void do_attempt(Group* g, uint64_t& rng) {

  const uint64_t r    = xorshift(rng);
  const unsigned mode = (unsigned)(r % 5u);

  // Rendezvous: line the notify up with the consumer's wait entry.
  if(mode != 0) {
    auto t0 = clk::now();
    while(g->ec.num_waiters() == 0) {
      if(g_stop.load(std::memory_order_relaxed)) return;
      if(clk::now() - t0 > std::chrono::milliseconds(50)) break;
      tiny_spin(64);
    }
  }

  // Randomized offset sweeping the (unknown, sub-us .. tens of us) window.
  switch(mode) {
    case 0: break;                                            // full race
    case 1: break;                                            // notify at once
    case 2: tiny_spin((unsigned)((r >> 8) % 2000u));  break;   // ~0-4us
    case 3: tiny_spin((unsigned)((r >> 8) % 20000u)); break;   // ~0-40us
    default:
      std::this_thread::sleep_for(
        std::chrono::microseconds(50 + (long)((r >> 8) % 200u))); // deep sleep
      break;
  }

  const uint64_t target = g->consumed.load(std::memory_order_relaxed) + 1;

  // publish predicate, then notify exactly once
  g->token.store(1, std::memory_order_seq_cst);
  if(r & 0x100000ull) g->ec.notify_one();
  else                g->ec.notify_n(1);   // size()==2 -> same notify_one path

  // A correct notifier consumes this within microseconds.
  bool ok = false;
  {
    auto t0 = clk::now();
    for(;;) {
      if(g->consumed.load(std::memory_order_seq_cst) >= target) { ok = true; break; }
      if(clk::now() - t0 > std::chrono::milliseconds(CONFIRM_MS_1)) break;
      tiny_spin(256);
      std::this_thread::yield();
    }
  }
  if(!ok) {                        // re-confirm: rule out scheduling hiccups
    auto t1 = clk::now();
    for(;;) {
      if(g->consumed.load(std::memory_order_seq_cst) >= target) { ok = true; break; }
      if(clk::now() - t1 > std::chrono::milliseconds(CONFIRM_MS_2)) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  if(!ok) {
    std::snprintf(g_reason, sizeof(g_reason),
      "lost wakeup: predicate published and notify_one() issued, but the only "
      "waiter stayed blocked for >%d ms (num_waiters=%zu, token=%d, mode=%u, "
      "attempts_in_this_group=%llu)",
      CONFIRM_MS_1 + CONFIRM_MS_2, g->ec.num_waiters(),
      g->token.load(std::memory_order_seq_cst), mode,
      (unsigned long long)g->attempts.load(std::memory_order_relaxed));
    g_fail.store(true, std::memory_order_seq_cst);
    g_stop.store(true, std::memory_order_seq_cst);
    return;
  }

  g->attempts.fetch_add(1, std::memory_order_relaxed);
}

static void producer_fn(Group* g, uint64_t seed) {
  uint64_t rng = seed | 1ull;
  uint64_t myround = 0;
  for(;;) {
    while(g_round.load(std::memory_order_acquire) == myround) {
      if(g_stop.load(std::memory_order_relaxed)) return;
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    if(g_stop.load(std::memory_order_relaxed)) return;
    myround = g_round.load(std::memory_order_acquire);

    for(int k = 0; k < ATTEMPTS_PER_ROUND; ++k) {
      if(g_stop.load(std::memory_order_relaxed)) break;
      do_attempt(g, rng);
    }
    g_done.fetch_add(1, std::memory_order_release);
  }
}

// keep every CPU busy so that a FUTEX_WAKE target tends to preempt the waker
static void burner_fn() {
  while(!g_stop.load(std::memory_order_relaxed)) tiny_spin(4000);
}

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  const size_t NG = (size_t)std::min(16u, std::max(4u, hw));   // groups
  const size_t NB = (size_t)std::max(1u, hw / 2u);             // burners

  std::fprintf(stderr, "hw=%u groups=%zu burners=%zu\n", hw, NG, NB);

  std::vector<Group*> gs;
  gs.reserve(NG);
  for(size_t i = 0; i < NG; ++i) gs.push_back(new Group());   // intentionally leaked

  std::vector<std::thread> threads;
  threads.reserve(2 * NG + NB);
  for(size_t i = 0; i < NG; ++i) threads.emplace_back(consumer_fn, gs[i]);
  for(size_t i = 0; i < NG; ++i)
    threads.emplace_back(producer_fn, gs[i],
                         0x9E3779B97F4A7C15ull * (uint64_t)(i + 1) + 0x2545F491u);
  for(size_t i = 0; i < NB; ++i) threads.emplace_back(burner_fn);

  const auto deadline = clk::now() + std::chrono::seconds(RUN_SECONDS);

  uint64_t round = 0;
  bool timed_out = false;
  while(!timed_out) {
    ++round;
    std::fprintf(stderr, "ROUND %llu\n", (unsigned long long)round);

    g_done.store(0, std::memory_order_release);
    g_round.store(round, std::memory_order_release);

    for(;;) {
      if(g_fail.load(std::memory_order_seq_cst)) {
        g_stop.store(true, std::memory_order_seq_cst);
        fail(g_reason);
      }
      if(g_done.load(std::memory_order_acquire) >= NG) break;
      if(clk::now() > deadline) { timed_out = true; break; }
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    if(g_fail.load(std::memory_order_seq_cst)) {
      g_stop.store(true, std::memory_order_seq_cst);
      fail(g_reason);
    }
    if(clk::now() > deadline) timed_out = true;
  }

  // ------------------------------- shutdown --------------------------------
  g_stop.store(true, std::memory_order_seq_cst);
  for(size_t i = 0; i < NG; ++i) gs[i]->quit.store(1, std::memory_order_seq_cst);

  for(int i = 0; i < 400; ++i) {
    bool all = true;
    for(size_t k = 0; k < NG; ++k) {
      if(!gs[k]->exited.load(std::memory_order_seq_cst)) {
        all = false;
        gs[k]->ec.notify_all();        // notify_all() is the non-buggy path
      }
    }
    if(all) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }

  if(g_fail.load(std::memory_order_seq_cst)) fail(g_reason);

  for(auto& t : threads) t.join();

  unsigned long long total = 0;
  for(size_t k = 0; k < NG; ++k)
    total += gs[k]->attempts.load(std::memory_order_relaxed);

  // exercises the ~AtomicNotifier() assertion on the waiter count as well
  for(size_t k = 0; k < NG; ++k) delete gs[k];

  std::fprintf(stderr,
    "no bug found: %llu notify_one() race attempts over %llu rounds\n",
    total, (unsigned long long)round);
  return 0;
}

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
// helpers
// ---------------------------------------------------------------------------

static inline long long now_ms() {
  using namespace std::chrono;
  return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

static inline void cpu_relax() {
#if defined(__i386__) || defined(__x86_64__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static inline void spin(uint32_t n) {
  for(uint32_t i = 0; i < n; ++i) cpu_relax();
}

// ---------------------------------------------------------------------------
// watchdog: turns a hang into a reported failure instead of a silent kill
// ---------------------------------------------------------------------------

static std::atomic<bool>        g_finished{false};
static std::atomic<long long>   g_hard{0};
static std::atomic<int>         g_round{0};
static std::atomic<const char*> g_phase{"init"};
static std::atomic<long long>   g_consumed{0};
static std::atomic<int>         g_exited{0};

static void watchdog_fn() {
  for(;;) {
    if(g_finished.load(std::memory_order_relaxed)) return;
    if(now_ms() > g_hard.load(std::memory_order_relaxed)) {
      std::fprintf(stderr,
        "watchdog: stuck in round %d, phase '%s', consumed=%lld, exited=%d\n",
        g_round.load(std::memory_order_relaxed),
        g_phase.load(std::memory_order_relaxed),
        g_consumed.load(std::memory_order_relaxed),
        g_exited.load(std::memory_order_relaxed));
      fail("watchdog timeout: threads made no progress (probable lost wakeup / permanently parked waiter)");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

// ---------------------------------------------------------------------------
// shared per-round state
// ---------------------------------------------------------------------------

struct Shared {
  alignas(64) std::atomic<int>       tokens{0};   // the user predicate
  alignas(64) std::atomic<long long> consumed{0};
  alignas(64) std::atomic<int>       done{0};
  alignas(64) std::atomic<int>       exited{0};
  tf::AtomicNotifier* ec{nullptr};
  size_t   N{0};
  uint32_t jitter{32};
};

static inline bool try_take(Shared& s) {
  int t = s.tokens.load(std::memory_order_seq_cst);
  while(t > 0) {
    if(s.tokens.compare_exchange_weak(t, t - 1,
        std::memory_order_seq_cst, std::memory_order_seq_cst)) {
      return true;
    }
  }
  return false;
}

// Canonical waiter usage from the class documentation.
static void consumer_fn(Shared* sp, size_t id, uint32_t seed) {
  Shared& s = *sp;
  uint32_t r = seed * 2654435761u + 1u; if(r == 0) r = 1u;
  auto nxt = [&r]() { r ^= r << 13; r ^= r >> 17; r ^= r << 5; return r; };

  for(;;) {
    if(try_take(s)) {                                  // predicate true -> act
      s.consumed.fetch_add(1, std::memory_order_seq_cst);
      g_consumed.fetch_add(1, std::memory_order_relaxed);
      spin(nxt() % 8u);
      continue;
    }
    // 'done' is only set after every produced token has been consumed,
    // so leaving here can never drop work.
    if(s.done.load(std::memory_order_seq_cst)) break;

    s.ec->prepare_wait(id);

    // ---- the race window: a notify landing here must not be lost ----
    uint32_t k = nxt();
    if((k & 7u) == 0u) std::this_thread::yield();
    else               spin(k % (s.jitter + 1u));
    // -----------------------------------------------------------------

    if(try_take(s)) {
      s.ec->cancel_wait(id);
      s.consumed.fetch_add(1, std::memory_order_seq_cst);
      g_consumed.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    if(s.done.load(std::memory_order_seq_cst)) {
      s.ec->cancel_wait(id);
      break;
    }
    s.ec->commit_wait(id);
  }

  s.exited.fetch_add(1, std::memory_order_seq_cst);
  g_exited.fetch_add(1, std::memory_order_relaxed);
}

// Canonical notifier usage: store predicate, then notify.
static void producer_fn(Shared* sp, int count, uint32_t seed) {
  Shared& s = *sp;
  uint32_t r = seed * 2246822519u + 1u; if(r == 0) r = 1u;
  auto nxt = [&r]() { r ^= r << 13; r ^= r >> 17; r ^= r << 5; return r; };

  int i = 0;
  while(i < count) {
    uint32_t k = nxt();
    int batch = 1;
    if((k & 31u) == 0u && i + 4 <= count) batch = 4;

    s.tokens.fetch_add(batch, std::memory_order_seq_cst);   // predicate = true

    // Sometimes delay so waiters get all the way into commit_wait (wake path),
    // sometimes notify instantly so waiters must observe the predicate.
    switch(k & 3u) {
      case 0:  break;
      case 1:  spin(k % (s.jitter + 1u)); break;
      case 2:  std::this_thread::yield(); break;
      default: spin((k >> 8) % 16u); break;
    }

    if(batch == 1) s.ec->notify_one();
    else           s.ec->notify_n(static_cast<size_t>(batch));

    i += batch;

    // occasionally go quiet so waiters really park in the futex
    if((k & 127u) == 0u) std::this_thread::sleep_for(std::chrono::microseconds(150));
  }
}

// ---------------------------------------------------------------------------

int main() {
  const long long t0 = now_ms();
  g_hard.store(t0 + 23000);
  std::thread(watchdog_fn).detach();

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  size_t N = size_t(hw) * 2;            // oversubscribe to force preemption
  if(N < 4)  N = 4;
  if(N > 16) N = 16;

  const int P      = 256;               // tokens per round
  const int PROBES = 6;                 // strict single-wake probes per round
  const int MAXR   = 500;

  for(int round = 1; round <= MAXR; ++round) {

    if(now_ms() - t0 > 14000) break;    // keep total runtime bounded

    g_round.store(round, std::memory_order_relaxed);
    std::fprintf(stderr, "ROUND %d\n", round);

    tf::AtomicNotifier* ec = new tf::AtomicNotifier(N);

    Shared s;
    s.ec     = ec;
    s.N      = N;
    s.jitter = 1u + uint32_t((round % 5) * 48);   // sweep window widths

    std::vector<std::thread> cons, prod;
    cons.reserve(N);

    g_phase.store("spawn", std::memory_order_relaxed);
    for(size_t i = 0; i < N; ++i) {
      cons.emplace_back(consumer_fn, &s, i,
                        uint32_t(round * 7919u + i * 104729u + 1u));
    }
    const int half = P / 2;
    prod.emplace_back(producer_fn, &s, half,     uint32_t(round * 31337u + 11u));
    prod.emplace_back(producer_fn, &s, P - half, uint32_t(round *  7717u + 23u));

    // ---------------- bulk produce/consume phase ----------------
    g_phase.store("produce/consume", std::memory_order_relaxed);
    long long rdl = now_ms() + 2000;
    while(s.consumed.load(std::memory_order_seq_cst) < P) {
      if(ec->num_waiters() > N) {
        fail("stale waiter registration: num_waiters() exceeded the number of "
             "waiting threads (a commit_wait returned without releasing its "
             "registration, so notify_* misjudges the presence of waiters)");
      }
      if(now_ms() > rdl) {
        fail("stall: tokens were produced and every token was followed by a "
             "notify, but consumers stopped consuming (lost wakeup)");
      }
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    for(auto& t : prod) t.join();

    // ---------------- strict single-wake probe phase ----------------
    // Go quiet so all consumers are parked in commit_wait, then hand out one
    // token with exactly one notify_one(). That wake may not be lost.
    g_phase.store("probe", std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    for(int k = 0; k < PROBES; ++k) {
      const long long before = s.consumed.load(std::memory_order_seq_cst);
      s.tokens.fetch_add(1, std::memory_order_seq_cst);
      ec->notify_one();
      const long long dl = now_ms() + 400;
      while(s.consumed.load(std::memory_order_seq_cst) <= before) {
        if(ec->num_waiters() > N) {
          fail("stale waiter registration: num_waiters() exceeded the number of "
               "waiting threads during the single-wake probe");
        }
        if(now_ms() > dl) {
          fail("lost wakeup: a token was published and notify_one() was issued "
               "while waiters were parked, but no waiter woke up");
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
      }
    }

    // ---------------- termination ----------------
    g_phase.store("terminate", std::memory_order_relaxed);
    s.done.store(1, std::memory_order_seq_cst);
    ec->notify_all();
    for(auto& t : cons) t.join();       // watchdog reports a hang here

    if(s.exited.load(std::memory_order_seq_cst) != int(N)) {
      fail("internal: not all consumers exited");
    }
    if(s.consumed.load(std::memory_order_seq_cst) != P + PROBES) {
      fail("tokens were published but never consumed: consumers left the loop "
           "with work outstanding (lost wakeup)");
    }
    if(ec->num_waiters() != 0) {
      fail("waiter count not restored to zero after all waiting threads "
           "finished: commit_wait leaks its waiter registration, which makes "
           "notify_* believe waiters exist forever and corrupts wakeup "
           "accounting");
    }

    delete ec;
  }

  g_finished.store(true, std::memory_order_relaxed);
  std::fprintf(stderr, "no bug found\n");
  return 0;
}

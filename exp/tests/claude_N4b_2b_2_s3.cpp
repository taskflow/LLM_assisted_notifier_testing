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
// Test below
// ---------------------------------------------------------------------------

#include <cstdint>
#include <random>
#include <algorithm>

namespace {

using clk = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr unsigned CMD_A    = 1;
constexpr unsigned CMD_B    = 2;
constexpr unsigned CMD_QUIT = 3;

struct Shared {
  tf::NonblockingNotifier* nf {nullptr};
  unsigned T {0};

  // command dispatch to the persistent workers
  alignas(64) std::atomic<unsigned> command {0};
  alignas(64) std::atomic<uint64_t> seq     {0};

  // phase A (rendezvous park / wake)
  alignas(64) std::atomic<unsigned> goA      {0};
  alignas(64) std::atomic<unsigned> enteredA {0};
  alignas(64) std::atomic<unsigned> wokeA    {0};

  // phase B (token storm)
  alignas(64) std::atomic<unsigned>  doneB    {0};
  alignas(64) std::atomic<int>       tokens   {0};
  alignas(64) std::atomic<long long> consumed {0};
  alignas(64) std::atomic<unsigned>  exitedB  {0};
};

// intentionally leaked (never destroyed): fail() may exit while threads run,
// and we must not trip the notifier's own destructor assertion on the way out.
Shared* S = nullptr;

bool wait_eq(std::atomic<unsigned>& a, unsigned v, std::chrono::milliseconds lim) {
  auto dl = clk::now() + lim;
  for(;;) {
    if(a.load(std::memory_order_seq_cst) == v) return true;
    if(clk::now() > dl)                        return a.load(std::memory_order_seq_cst) == v;
    std::this_thread::sleep_for(50us);
  }
}

inline void tiny_spin(int n) {
  for(volatile int i = 0; i < n; ++i) { }
}

// ---------------------------------------------------------------------------
// Phase A: all T threads park at once; main releases them only afterwards.
// ---------------------------------------------------------------------------
void phase_A(unsigned id) {

  auto* nf = S->nf;

  nf->prepare_wait(id);

  // main never sets goA before every thread has incremented enteredA, so on a
  // correct run this branch is not taken; kept for protocol correctness.
  if(S->goA.load(std::memory_order_seq_cst) != 0) {
    nf->cancel_wait(id);
  }
  else {
    S->enteredA.fetch_add(1, std::memory_order_seq_cst);
    nf->commit_wait(id);

    // A correct commit_wait() only returns after a notifier consumed this
    // waiter, and every notify is issued strictly after goA = true.
    if(S->goA.load(std::memory_order_seq_cst) == 0) {
      bool ok = false;
      // Guard against a purely speculative stale read; this window is tiny
      // (a few hundred ns) compared to how long main withholds the notify.
      for(int i = 0; i < 32 && !ok; ++i) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        ok = (S->goA.load(std::memory_order_seq_cst) != 0);
      }
      if(!ok) {
        fail("commit_wait() returned although the predicate was still false and "
             "no notification had been issued yet (waiter never parked)");
      }
    }
  }

  S->wokeA.fetch_add(1, std::memory_order_seq_cst);
}

// ---------------------------------------------------------------------------
// Phase B: classic event-count consumer loop against a token counter.
// ---------------------------------------------------------------------------
void phase_B(unsigned id) {

  auto* nf = S->nf;

  for(;;) {
    // read 'done' BEFORE the token snapshot: if we later see done==true and
    // no token, every produced token is guaranteed to be visible/consumed.
    const bool d = (S->doneB.load(std::memory_order_seq_cst) != 0);

    int t = S->tokens.load(std::memory_order_seq_cst);
    bool got = false;
    while(t > 0) {
      if(S->tokens.compare_exchange_weak(t, t - 1,
                                         std::memory_order_seq_cst,
                                         std::memory_order_seq_cst)) {
        got = true;
        break;
      }
    }
    if(got) {
      S->consumed.fetch_add(1, std::memory_order_seq_cst);
      continue;
    }
    if(d) break;

    nf->prepare_wait(id);
    if(S->tokens.load(std::memory_order_seq_cst) > 0 ||
       S->doneB.load(std::memory_order_seq_cst)  != 0) {
      nf->cancel_wait(id);
      continue;
    }
    nf->commit_wait(id);
  }

  S->exitedB.fetch_add(1, std::memory_order_seq_cst);
}

void worker(unsigned id) {
  uint64_t last = 0;
  for(;;) {
    uint64_t s;
    int spin = 0;
    while((s = S->seq.load(std::memory_order_acquire)) == last) {
      if(++spin < 4096) std::this_thread::yield();
      else              std::this_thread::sleep_for(100us);
    }
    last = s;
    const unsigned c = S->command.load(std::memory_order_acquire);
    if(c == CMD_QUIT) return;
    if(c == CMD_A) phase_A(id);
    else           phase_B(id);
  }
}

} // namespace

int main() {

  unsigned hw = std::thread::hardware_concurrency();
  if(hw == 0) hw = 4;
  unsigned T = 2u * hw;
  T = std::max(4u, std::min(T, 24u));

  S       = new Shared();
  S->T    = T;
  S->nf   = new tf::NonblockingNotifier(T);   // leaked on purpose

  std::vector<std::thread> ws;
  ws.reserve(T);
  for(unsigned i = 0; i < T; ++i) ws.emplace_back(worker, i);

  const auto t0     = clk::now();
  const auto budget = 10s;                    // no new round starts after this
  std::mt19937 rng(20240607u);

  const int    MAX_ROUNDS = 1000;
  const int    K          = 2000;             // tokens produced per round

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    if(clk::now() - t0 > budget) break;

    std::fprintf(stderr, "ROUND %d\n", round);

    // ---------------- phase A : rendezvous park / wake -----------------
    S->goA.store(0, std::memory_order_seq_cst);
    S->enteredA.store(0, std::memory_order_seq_cst);
    S->wokeA.store(0, std::memory_order_seq_cst);
    S->command.store(CMD_A, std::memory_order_release);
    S->seq.fetch_add(1, std::memory_order_release);

    if(!wait_eq(S->enteredA, T, 3000ms)) {
      fail("waiters never reached commit_wait() (stuck inside prepare_wait/commit_wait)");
    }

    const bool slow = (round % 4 == 1);

    if(slow) {
      // Nobody has notified yet: on a correct notifier the waiters must show
      // up as committed waiters.  If not a single one ever parks, commit_wait
      // is returning instead of blocking.
      size_t best = 0;
      auto dl = clk::now() + 500ms;
      for(;;) {
        size_t nw = S->nf->num_waiters();
        best = std::max(best, nw);
        if(nw == T || clk::now() > dl) break;
        std::this_thread::sleep_for(100us);
      }
      if(best == 0) {
        fail("no thread ever became a committed waiter although all threads called "
             "commit_wait() and nothing was notified (commit_wait does not park)");
      }
    }
    else {
      switch(rng() % 4u) {
        case 0:  break;                                       // notify immediately
        case 1:  std::this_thread::yield();                   break;
        case 2:  tiny_spin(200 + int(rng() % 2000u));         break;
        default: std::this_thread::sleep_for(50us);           break;
      }
    }

    // publish predicate, then notify (never the other way round)
    S->goA.store(1, std::memory_order_seq_cst);

    switch(round % 3) {
      case 0:
        S->nf->notify_all();
        break;
      case 1: {
        unsigned h = T / 2;
        S->nf->notify_n(h);
        S->nf->notify_n(T - h);
        break;
      }
      default:
        for(unsigned i = 0; i < T; ++i) S->nf->notify_one();
        break;
    }

    if(!wait_eq(S->wokeA, T, 3000ms)) {
      fail("lost wakeup: some committed/pre-waiting threads were never released "
           "although the predicate was published and all waiters were notified");
    }
    if(S->nf->num_waiters() != 0) {
      fail("a waiter is still marked as waiting after every waiter returned from "
           "commit_wait() (inconsistent waiter state)");
    }

    // ---------------- phase B : token storm ----------------------------
    S->doneB.store(0, std::memory_order_seq_cst);
    S->tokens.store(0, std::memory_order_seq_cst);
    S->consumed.store(0, std::memory_order_seq_cst);
    S->exitedB.store(0, std::memory_order_seq_cst);
    S->command.store(CMD_B, std::memory_order_release);
    S->seq.fetch_add(1, std::memory_order_release);

    for(int k = 0; k < K; ++k) {
      S->tokens.fetch_add(1, std::memory_order_seq_cst);   // predicate first
      S->nf->notify_one();                                 // then notify
      if((k & 63) == 63)     std::this_thread::sleep_for(50us);  // let them park
      else if((k & 7) == 7)  std::this_thread::yield();          // widen the window
    }

    S->doneB.store(1, std::memory_order_seq_cst);
    S->nf->notify_all();     // exactly one final notification: no re-notify loop

    if(!wait_eq(S->exitedB, T, 3000ms)) {
      fail("lost wakeup: consumers stayed parked after the predicate was published "
           "and notify_all() was issued");
    }
    if(S->consumed.load(std::memory_order_seq_cst) != (long long)K) {
      fail("token accounting mismatch: consumers stopped while tokens were still "
           "outstanding (lost wakeup / lost notification)");
    }
    if(S->nf->num_waiters() != 0) {
      fail("waiter left in waiting state after all consumers finished");
    }
  }

  // shut down the workers
  S->command.store(CMD_QUIT, std::memory_order_release);
  S->seq.fetch_add(1, std::memory_order_release);
  for(auto& t : ws) t.join();

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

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
#include <algorithm>

// ---------------------------------------------------------------------------
// Lost-wakeup hunt for tf::NonblockingNotifier.
//
// The vulnerable window is *inside* commit_wait(): between the CAS that pushes
// the waiter onto the lock-free stack and the moment _park() marks the waiter
// as kWaiting.  A notifier that pops the waiter in that window may signal a
// waiter that has not yet published kWaiting; if the park path then blindly
// stores kWaiting, the signal is lost and the thread is parked forever (it is
// no longer reachable from the stack).
//
// Therefore the test must make notifications collide with commit_wait(), not
// wait for threads to be fully parked first:
//
//   race phase : W workers spin through prepare_wait()/commit_wait() while
//                spammer threads (and the workers themselves) hammer
//                notify_one()/notify_n()/notify_all().
//   drain phase: the wait predicate is published and notify_all() is issued
//                repeatedly until every worker has left the notifier.  With a
//                correct notifier each worker is running, pre-waiting, or on
//                the stack, so this always terminates.  A thread that got the
//                signal overwritten is unreachable -> timeout -> bug found.
// ---------------------------------------------------------------------------

namespace {

struct alignas(64) Slot {
  std::atomic<uint64_t> commits {0};
  std::atomic<uint32_t> inwait  {0};
};

std::atomic<bool>     g_stop    {false};
std::atomic<uint64_t> g_drain   {0};   // drain requested for round r when g_drain >= r
std::atomic<uint64_t> g_round   {1};   // gate: workers leave the gate when g_round > myround
std::atomic<uint64_t> g_arrived {0};   // workers parked on the gate this round
std::atomic<bool>     g_spam    {false};

Slot*  g_slots = nullptr;
char   g_buf[768];

inline uint64_t xr(uint64_t& s) {
  s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

inline void jitter(uint64_t n) {
  volatile unsigned s = 0;
  for(uint64_t i = 0; i < n; ++i) { s = s + 1u; }
}

void worker_main(tf::NonblockingNotifier* nf, size_t wid) {

  uint64_t myround = 1;
  uint64_t rs = 0x9e3779b97f4a7c15ull * (wid + 1) + 0x12345678ull;

  for(;;) {

    if(g_stop.load(std::memory_order_seq_cst)) {
      return;
    }

    // ---- round gate: leave the notifier completely while draining ---------
    if(g_drain.load(std::memory_order_seq_cst) >= myround) {
      g_arrived.fetch_add(1, std::memory_order_seq_cst);
      uint64_t r = g_round.load(std::memory_order_acquire);
      while(r <= myround && !g_stop.load(std::memory_order_seq_cst)) {
        g_round.wait(r, std::memory_order_relaxed);
        r = g_round.load(std::memory_order_acquire);
      }
      if(g_stop.load(std::memory_order_seq_cst)) {
        return;
      }
      myround = r;
      continue;
    }

    // ---- race phase: keep wakeups circulating, then park again ------------
    const uint64_t r = xr(rs);

    if(r & 1ull) {
      nf->notify_one();                       // workers notify each other too
    }
    if((r & 6ull) == 0) {
      jitter((r >> 3) & 0x7f);                // de-synchronise the threads
    }

    nf->prepare_wait(wid);
    if(g_stop.load(std::memory_order_seq_cst) ||
       g_drain.load(std::memory_order_seq_cst) >= myround) {
      nf->cancel_wait(wid);
      continue;
    }

    g_slots[wid].commits.fetch_add(1, std::memory_order_relaxed);
    g_slots[wid].inwait.store(1, std::memory_order_relaxed);
    nf->commit_wait(wid);                     // <-- the vulnerable call
    g_slots[wid].inwait.store(0, std::memory_order_relaxed);
  }
}

void spammer_main(tf::NonblockingNotifier* nf, size_t id, size_t W) {

  uint64_t rs = 0xda3e39cb94b95bdbull * (id + 7) + 0x9e3779b9ull;

  while(!g_stop.load(std::memory_order_relaxed)) {

    if(!g_spam.load(std::memory_order_relaxed)) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
      continue;
    }

    const uint64_t r = xr(rs) % 1000;
    if(r < 800) {
      nf->notify_one();                       // narrowest, most precise pop
    }
    else if(r < 970) {
      const size_t m = (W > 1) ? (1 + (xr(rs) % (W - 1))) : 1;  // stays on notify_n path
      nf->notify_n(m);
    }
    else {
      nf->notify_all();
    }
  }
}

} // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) hc = 4;

  size_t W = static_cast<size_t>(hc) * 2;     // oversubscribe: widens the window
  if(W < 4)  W = 4;
  if(W > 24) W = 24;
  const size_t S = 2;                         // dedicated notifier threads

  tf::NonblockingNotifier notifier(W);

  std::vector<Slot> slots(W);
  g_slots = slots.data();

  std::vector<std::thread> workers;
  std::vector<std::thread> spammers;
  workers.reserve(W);
  spammers.reserve(S);
  for(size_t i = 0; i < W; ++i) workers.emplace_back(worker_main, &notifier, i);
  for(size_t i = 0; i < S; ++i) spammers.emplace_back(spammer_main, &notifier, i, W);

  const auto t0            = std::chrono::steady_clock::now();
  const auto budget        = std::chrono::seconds(14);
  const auto drain_timeout = std::chrono::seconds(5);
  const int  max_round     = 4000;

  int last_round = 0;

  for(int round = 1; round <= max_round; ++round) {

    last_round = round;
    std::fprintf(stderr, "ROUND %d\n", round);

    // ---- (1) race: notifications collide with commit_wait() ---------------
    g_spam.store(true, std::memory_order_seq_cst);
    std::this_thread::sleep_for(std::chrono::milliseconds(8 + (round % 5) * 4));
    g_spam.store(false, std::memory_order_seq_cst);

    // ---- (2) drain: publish the predicate, then notify_all() until empty --
    g_drain.store(static_cast<uint64_t>(round), std::memory_order_seq_cst);

    const auto deadline = std::chrono::steady_clock::now() + drain_timeout;
    while(g_arrived.load(std::memory_order_seq_cst) < W) {

      notifier.notify_all();

      if(std::chrono::steady_clock::now() >= deadline) {
        size_t stuck = 0, first = static_cast<size_t>(-1);
        for(size_t i = 0; i < W; ++i) {
          if(g_slots[i].inwait.load(std::memory_order_relaxed)) {
            ++stuck;
            if(first == static_cast<size_t>(-1)) first = i;
          }
        }
        std::snprintf(g_buf, sizeof(g_buf),
          "lost wakeup (round %d): only %llu of %zu workers left the notifier "
          "after %d s of repeated notify_all(); %zu worker(s) still blocked "
          "inside commit_wait() (first = worker %zu); notifier reports %zu "
          "committed waiter(s) -- a signal was delivered to a waiter before it "
          "published its parked state and was overwritten",
          round,
          (unsigned long long)g_arrived.load(std::memory_order_seq_cst), W,
          (int)std::chrono::duration_cast<std::chrono::seconds>(drain_timeout).count(),
          stuck, first, notifier.num_waiters());
        fail(g_buf);
      }

      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }

    // every worker is now parked on the gate, i.e. outside the notifier
    const size_t left = notifier.num_waiters();
    if(left != 0) {
      std::snprintf(g_buf, sizeof(g_buf),
        "inconsistent waiter accounting (round %d): all %zu workers are outside "
        "the notifier but it still reports %zu committed waiter(s)",
        round, W, left);
      fail(g_buf);
    }

    if(std::chrono::steady_clock::now() - t0 > budget) {
      break;      // leave all workers on the gate
    }

    // ---- (3) next round ---------------------------------------------------
    g_arrived.store(0, std::memory_order_seq_cst);
    g_round.fetch_add(1, std::memory_order_seq_cst);
    g_round.notify_all();
  }

  // shutdown: all workers sit on the gate, none of them is inside the notifier
  g_stop.store(true, std::memory_order_seq_cst);
  g_round.fetch_add(1, std::memory_order_seq_cst);
  g_round.notify_all();

  for(auto& t : workers)  t.join();
  for(auto& t : spammers) t.join();

  unsigned long long total = 0;
  for(size_t i = 0; i < W; ++i) {
    total += g_slots[i].commits.load(std::memory_order_relaxed);
  }
  std::fprintf(stderr,
    "no bug found (rounds=%d, workers=%zu, commit_wait calls=%llu)\n",
    last_round, W, total);

  return 0;
}

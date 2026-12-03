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

namespace {

struct Pair {
  explicit Pair(int i) : id(i), notifier(new tf::AtomicNotifier(1)) {}

  ~Pair() {
    delete notifier;
  }

  Pair(const Pair&) = delete;
  Pair& operator=(const Pair&) = delete;

  int id;
  tf::AtomicNotifier* notifier;

  std::atomic<int> flag{0};
  std::atomic<int> go{0};
  std::atomic<int> stop{0};

  std::atomic<int> waiter_done{0};
  std::atomic<int> signaler_done{0};
  std::atomic<int> waiter_status{0};
};

// Small compiler-visible delay.  The exact instruction mix is less important
// than sweeping many relative timings between the waiter and notifier.
inline void tiny_delay(unsigned n) noexcept {
  for(unsigned i = 0; i < n; ++i) {
    std::atomic_signal_fence(std::memory_order_acq_rel);
  }
}

inline uint32_t mix32(uint32_t x) noexcept {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

inline void wait_a_bit(unsigned& spins) {
  ++spins;
  if((spins & 0x3ffu) == 0) {
    std::this_thread::yield();
  }
  else {
    std::atomic_signal_fence(std::memory_order_acq_rel);
  }
}

void waiter_thread(Pair* p) {
  for(int round = 1; ; ++round) {

    unsigned spins = 0;
    while(p->go.load(std::memory_order_acquire) < round) {
      if(p->stop.load(std::memory_order_acquire)) {
        return;
      }
      wait_a_bit(spins);
    }

    if(p->stop.load(std::memory_order_acquire)) {
      return;
    }

    p->waiter_status.store(1, std::memory_order_release);

    if(p->flag.load(std::memory_order_relaxed)) {
      p->waiter_status.store(4, std::memory_order_release);
      p->waiter_done.store(round, std::memory_order_release);
      continue;
    }

    uint32_t m = mix32(static_cast<uint32_t>(round) * 0x9e3779b9u
                     + static_cast<uint32_t>(p->id) * 0x85ebca6bu);

    // Delay after the first false predicate check.  This deliberately lets the
    // notifier sometimes run before prepare_wait, sometimes during it, and
    // sometimes just after it.
    tiny_delay(m & 0x3ffu);

    p->notifier->prepare_wait(0);
    p->waiter_status.store(2, std::memory_order_release);

    // A very small post-prepare skew increases the chance that the notifier's
    // state check and the waiter's second predicate check overlap.
    tiny_delay((m >> 10) & 0x1fu);

    if(p->flag.load(std::memory_order_relaxed)) {
      p->notifier->cancel_wait(0);
      p->waiter_status.store(4, std::memory_order_release);
      p->waiter_done.store(round, std::memory_order_release);
      continue;
    }

    p->waiter_status.store(3, std::memory_order_release);
    p->notifier->commit_wait(0);

    p->waiter_status.store(4, std::memory_order_release);
    p->waiter_done.store(round, std::memory_order_release);
  }
}

void signaler_thread(Pair* p) {
  for(int round = 1; ; ++round) {

    unsigned spins = 0;
    while(p->go.load(std::memory_order_acquire) < round) {
      if(p->stop.load(std::memory_order_acquire)) {
        return;
      }
      wait_a_bit(spins);
    }

    if(p->stop.load(std::memory_order_acquire)) {
      return;
    }

    uint32_t m = mix32(static_cast<uint32_t>(round) * 0xc2b2ae35u
                     + static_cast<uint32_t>(p->id) * 0x27d4eb2fu);

    tiny_delay(m & 0x3ffu);

    p->flag.store(1, std::memory_order_relaxed);
    p->notifier->notify_one();

    p->signaler_done.store(round, std::memory_order_release);
  }
}

}  // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();

  // Use enough pairs to create concurrent pressure, but avoid extreme
  // oversubscription because the detector is timeout-based.
  int pairs_count = 2;
  if(hc >= 4) {
    pairs_count = static_cast<int>(hc);
  }
  if(pairs_count < 2) {
    pairs_count = 2;
  }
  if(pairs_count > 12) {
    pairs_count = 12;
  }

  constexpr int MAX_ROUNDS = 20000;
  constexpr auto TIME_LIMIT = std::chrono::seconds(22);
  constexpr auto LOST_WAKE_TIMEOUT = std::chrono::milliseconds(1000);

  std::vector<Pair*> pairs;
  pairs.reserve(static_cast<size_t>(pairs_count));

  for(int i = 0; i < pairs_count; ++i) {
    pairs.push_back(new Pair(i));
  }

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(pairs_count) * 2u);

  for(Pair* p : pairs) {
    threads.emplace_back(waiter_thread, p);
    threads.emplace_back(signaler_thread, p);
  }

  auto test_begin = std::chrono::steady_clock::now();

  for(int round = 1; round <= MAX_ROUNDS; ++round) {

    if(std::chrono::steady_clock::now() - test_begin > TIME_LIMIT) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);

    for(Pair* p : pairs) {
      p->flag.store(0, std::memory_order_relaxed);
      p->waiter_done.store(0, std::memory_order_relaxed);
      p->signaler_done.store(0, std::memory_order_relaxed);
      p->waiter_status.store(0, std::memory_order_relaxed);
    }

    for(Pair* p : pairs) {
      p->go.store(round, std::memory_order_release);
    }

    auto round_begin = std::chrono::steady_clock::now();

    for(;;) {
      bool all_waiters_done = true;
      bool all_signalers_done = true;

      for(Pair* p : pairs) {
        if(p->waiter_done.load(std::memory_order_acquire) != round) {
          all_waiters_done = false;
        }
        if(p->signaler_done.load(std::memory_order_acquire) != round) {
          all_signalers_done = false;
        }
      }

      if(all_waiters_done && all_signalers_done) {
        break;
      }

      auto now = std::chrono::steady_clock::now();

      if(now - round_begin > LOST_WAKE_TIMEOUT) {
        for(Pair* p : pairs) {
          int wd = p->waiter_done.load(std::memory_order_acquire);
          int sd = p->signaler_done.load(std::memory_order_acquire);
          int ws = p->waiter_status.load(std::memory_order_acquire);
          int fl = p->flag.load(std::memory_order_relaxed);

          if(wd != round &&
             sd == round &&
             ws == 3 &&
             fl == 1 &&
             p->notifier->num_waiters() != 0) {

            // Try to release the waiter before reporting.  If this was a real
            // lost wake, this extra notification should be sufficient, but the
            // process exits via fail either way.
            p->notifier->notify_all();
            fail("lost wakeup: notifier completed while waiter remained committed");
          }
        }
      }

      if(now - test_begin > TIME_LIMIT) {
        // Do not let the test run up against the external 30 second kill.  If
        // this is a genuine notifier bug, the timeout detector above should
        // have reported it once the signaler completed.
        break;
      }

      std::this_thread::yield();
    }
  }

  for(Pair* p : pairs) {
    p->stop.store(1, std::memory_order_release);
    p->flag.store(1, std::memory_order_relaxed);
    p->go.store(MAX_ROUNDS + 1, std::memory_order_release);
    p->notifier->notify_all();
  }

  for(std::thread& t : threads) {
    t.join();
  }

  for(Pair* p : pairs) {
    delete p;
  }

  return 0;
}

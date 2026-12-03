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

using clk = std::chrono::steady_clock;

static bool spin_until(std::atomic<int>& v, int target, int ms) {
  auto deadline = clk::now() + std::chrono::milliseconds(ms);
  while(clk::now() < deadline) {
    if(v.load(std::memory_order_acquire) >= target) return true;
    std::this_thread::yield();
  }
  return v.load(std::memory_order_acquire) >= target;
}

int main() {

  const unsigned hc = std::thread::hardware_concurrency();
  const int N = (int)std::max(4u, std::min(8u, hc ? hc : 4u));

  const int MAX_ROUNDS = 300;
  const auto global_deadline = clk::now() + std::chrono::seconds(20);

  for(int round = 0; round < MAX_ROUNDS; ++round) {

    if(clk::now() > global_deadline) break;

    std::fprintf(stderr, "ROUND %d\n", round);

    // Leak the notifier on purpose: the waiter count bookkeeping after
    // commit_wait is an implementation detail we do not want to depend on,
    // and the destructor asserts on it.
    tf::AtomicNotifier* ec = new tf::AtomicNotifier((size_t)N);

    std::atomic<int> prepared{0};
    std::atomic<int> woken{0};
    std::atomic<bool> predicate{false};

    std::vector<std::thread> ts;
    ts.reserve(N);

    for(int i = 0; i < N; ++i) {
      ts.emplace_back([&, i]{
        // stagger a bit to vary interleavings across rounds
        for(int s = 0; s < (i * (round % 7)); ++s) std::this_thread::yield();

        if(predicate.load(std::memory_order_acquire)) {
          // must not happen before main sets it, but handle the protocol anyway
          prepared.fetch_add(1, std::memory_order_release);
          woken.fetch_add(1, std::memory_order_release);
          return;
        }
        ec->prepare_wait((size_t)i);
        if(predicate.load(std::memory_order_acquire)) {
          ec->cancel_wait((size_t)i);
          prepared.fetch_add(1, std::memory_order_release);
          woken.fetch_add(1, std::memory_order_release);
          return;
        }
        // committed waiter state
        prepared.fetch_add(1, std::memory_order_release);
        ec->commit_wait((size_t)i);
        woken.fetch_add(1, std::memory_order_release);
      });
    }

    // 1) force all threads into the committed waiter state
    if(!spin_until(prepared, N, 5000)) {
      fail("threads failed to reach prepare_wait within timeout");
    }
    // give every thread time to actually block inside commit_wait
    auto d = clk::now() + std::chrono::milliseconds(30);
    while(clk::now() < d) std::this_thread::yield();

    if(ec->num_waiters() != (size_t)N) {
      fail("not all threads registered as waiters before notify");
    }
    if(woken.load(std::memory_order_acquire) != 0) {
      fail("a thread woke up before any notification was issued");
    }

    // notify
    predicate.store(true, std::memory_order_release);
    ec->notify_all();

    // 2) timeout to detect deadlock / lost wakeup
    // 3) exactly N threads must wake
    if(!spin_until(woken, N, 3000)) {
      std::fprintf(stderr, "woken=%d expected=%d\n",
                   woken.load(std::memory_order_acquire), N);
      fail("lost wakeup: not all committed waiters were woken by notify_all");
    }

    if(woken.load(std::memory_order_acquire) != N) {
      fail("unexpected number of wakeups");
    }

    for(auto& t : ts) t.join();

    if(woken.load(std::memory_order_acquire) != N) {
      fail("unexpected number of wakeups after join");
    }
  }

  std::fprintf(stderr, "no bug found\n");
  return 0;
}

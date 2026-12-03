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

int main() {
  using namespace std::chrono;

  unsigned hc = std::thread::hardware_concurrency();
  int W = hc ? static_cast<int>(hc) : 8;
  if(W < 8) {
    W = 8;
  }
  if(W > 32) {
    W = 32;
  }

  constexpr int ROUNDS = 200;

  tf::NonblockingNotifier notifier(static_cast<size_t>(W));

  std::atomic<bool> predicate {false};
  std::atomic<bool> stop {false};

  std::atomic<int> phase {0};
  std::atomic<int> commit_phase {0};

  std::atomic<int> ready {0};
  std::atomic<int> entered_commit {0};
  std::atomic<int> done {0};

  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(W));

  for(int id=0; id<W; ++id) {
    workers.emplace_back([&, id] {
      for(int r=1; r<=ROUNDS; ++r) {

        int p = phase.load(std::memory_order_acquire);
        while(p < r) {
          phase.wait(p, std::memory_order_acquire);
          p = phase.load(std::memory_order_acquire);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        if(predicate.load(std::memory_order_seq_cst)) {
          fail("predicate was true before prepare_wait");
        }

        notifier.prepare_wait(static_cast<size_t>(id));

        // This is the required second predicate check in the two-phase protocol.
        // Main has not notified yet, so this must still be false.
        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(static_cast<size_t>(id));
          fail("predicate became true before the controlled notify point");
        }

        ready.fetch_add(1, std::memory_order_release);

        int c = commit_phase.load(std::memory_order_acquire);
        while(c < r) {
          commit_phase.wait(c, std::memory_order_acquire);
          c = commit_phase.load(std::memory_order_acquire);
        }

        entered_commit.fetch_add(1, std::memory_order_release);

        // If the implementation is correct, the earlier notify consumed this
        // pre-waiter and commit_wait must return immediately.
        notifier.commit_wait(static_cast<size_t>(id));

        if(!predicate.load(std::memory_order_seq_cst)) {
          fail("commit_wait returned while predicate was still false");
        }

        done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  auto wait_for_count = [](std::atomic<int>& counter, int target, milliseconds limit) {
    auto start = steady_clock::now();
    while(counter.load(std::memory_order_acquire) < target) {
      if(steady_clock::now() - start > limit) {
        return false;
      }
      std::this_thread::sleep_for(microseconds(50));
    }
    return true;
  };

  auto suite_start = steady_clock::now();

  for(int r=1; r<=ROUNDS; ++r) {
    if(steady_clock::now() - suite_start > seconds(20)) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    predicate.store(false, std::memory_order_seq_cst);
    ready.store(0, std::memory_order_release);
    entered_commit.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);

    phase.store(r, std::memory_order_release);
    phase.notify_all();

    if(!wait_for_count(ready, W, seconds(5))) {
      fail("not all workers reached the pre-wait race window");
    }

    // Keep every waiter in the vulnerable interval:
    // prepare_wait has run and the second predicate check saw false, but
    // commit_wait has not yet been called.
    std::this_thread::sleep_for(microseconds(200));

    predicate.store(true, std::memory_order_seq_cst);

    if(r & 1) {
      for(int i=0; i<W; ++i) {
        notifier.notify_one();
      }
    }
    else {
      notifier.notify_all();
    }

    // Make it highly likely that the notify operation has fully consumed the
    // pre-waiters before any worker enters commit_wait.
    std::this_thread::sleep_for(microseconds(200));

    commit_phase.store(r, std::memory_order_release);
    commit_phase.notify_all();

    if(!wait_for_count(entered_commit, W, seconds(5))) {
      fail("not all workers attempted commit_wait after release");
    }

    if(!wait_for_count(done, W, seconds(5))) {
      fail("lost wakeup: notified pre-waiters did not return from commit_wait");
    }
  }

  stop.store(true, std::memory_order_release);
  phase.store(ROUNDS + 1, std::memory_order_release);
  commit_phase.store(ROUNDS + 1, std::memory_order_release);
  phase.notify_all();
  commit_phase.notify_all();

  for(auto& t : workers) {
    t.join();
  }

  return 0;
}

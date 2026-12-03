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
  size_t N = hc ? static_cast<size_t>(hc) : 4;
  if(N < 4) {
    N = 4;
  }
  if(N > 16) {
    N = 16;
  }

  tf::AtomicNotifier notifier(N);

  std::atomic<int> start_round {0};
  std::atomic<int> commit_gate {0};
  std::atomic<int> finish_round {0};

  std::atomic<int> prepared {0};
  std::atomic<int> entering_commit {0};
  std::atomic<int> woke {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t i=0; i<N; ++i) {
    threads.emplace_back([&, i] {
      for(int r=1; ; ++r) {

        int sr = start_round.load();
        while(sr < r && !stop.load()) {
          start_round.wait(sr);
          sr = start_round.load();
        }
        if(stop.load()) {
          break;
        }

        notifier.prepare_wait(i);
        prepared.fetch_add(1);
        prepared.notify_all();

        int cg = commit_gate.load();
        while(cg < r && !stop.load()) {
          commit_gate.wait(cg);
          cg = commit_gate.load();
        }

        if(stop.load()) {
          notifier.cancel_wait(i);
          break;
        }

        entering_commit.fetch_add(1);
        entering_commit.notify_all();

        notifier.commit_wait(i);

        woke.fetch_add(1);
        woke.notify_all();

        int fr = finish_round.load();
        while(fr < r && !stop.load()) {
          finish_round.wait(fr);
          fr = finish_round.load();
        }

        if(stop.load()) {
          break;
        }
      }
    });
  }

  auto wait_until_or_fail = [](auto&& pred, const char* why) {
    const auto deadline = steady_clock::now() + seconds(4);
    while(!pred()) {
      if(steady_clock::now() >= deadline) {
        fail(why);
      }
      std::this_thread::sleep_for(microseconds(50));
    }
  };

  const auto test_deadline = steady_clock::now() + seconds(20);
  const int MAX_ROUNDS = 20000;

  int last_round = 0;

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    if(steady_clock::now() >= test_deadline) {
      break;
    }

    last_round = r;
    std::fprintf(stderr, "ROUND %d\n", r);

    prepared.store(0);
    entering_commit.store(0);
    woke.store(0);

    start_round.store(r);
    start_round.notify_all();

    wait_until_or_fail([&] {
      int p = prepared.load();
      if(p > static_cast<int>(N)) {
        fail("too many threads prepared");
      }
      return p == static_cast<int>(N) && notifier.num_waiters() == N;
    }, "timeout waiting for all waiters to prepare");

    commit_gate.store(r);
    commit_gate.notify_all();

    wait_until_or_fail([&] {
      int e = entering_commit.load();
      if(e > static_cast<int>(N)) {
        fail("too many threads entered commit_wait");
      }
      return e == static_cast<int>(N) && notifier.num_waiters() == N;
    }, "timeout forcing all waiters into commit_wait");

    std::this_thread::sleep_for(microseconds(200));

    if(woke.load() != 0) {
      fail("waiter woke before notify_all");
    }

    if(notifier.num_waiters() != N) {
      fail("waiter count changed before notify_all");
    }

    notifier.notify_all();

    wait_until_or_fail([&] {
      int w = woke.load();
      if(w > static_cast<int>(N)) {
        fail("too many threads woke");
      }
      return w == static_cast<int>(N);
    }, "timeout after notify_all; possible lost wakeup");

    wait_until_or_fail([&] {
      return notifier.num_waiters() == 0;
    }, "all threads reported wakeup but notifier still has waiters");

    if(woke.load() != static_cast<int>(N)) {
      fail("wrong number of threads woke");
    }

    finish_round.store(r);
    finish_round.notify_all();
  }

  finish_round.store(last_round);
  finish_round.notify_all();

  stop.store(true);
  start_round.fetch_add(1);
  start_round.notify_all();
  commit_gate.fetch_add(1);
  commit_gate.notify_all();
  finish_round.fetch_add(1);
  finish_round.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier has waiters at end of test");
  }

  return 0;
}

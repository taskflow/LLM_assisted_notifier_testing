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

#include <algorithm>
#include <memory>

struct Slot {
  tf::AtomicNotifier notifier;
  std::atomic<int> pred;
  std::atomic<int> stage;          // 0 idle, 1 prepared/entering, 2 in commit_wait, 3 done
  std::atomic<int> waiter_done;
  std::atomic<int> notifier_done;

  Slot() :
    notifier(1),
    pred(0),
    stage(0),
    waiter_done(0),
    notifier_done(0) {
  }
};

int main() {
  using clock = std::chrono::steady_clock;

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 4;
  }

  const int PAIRS = static_cast<int>(std::min<unsigned>(16, std::max<unsigned>(2, hc)));
  const int MAX_ROUNDS = 20000;
  const auto deadline = clock::now() + std::chrono::seconds(23);

  std::vector<std::unique_ptr<Slot>> slots;
  slots.reserve(PAIRS);
  for(int i=0; i<PAIRS; ++i) {
    slots.emplace_back(std::make_unique<Slot>());
  }

  std::atomic<int> current_round{0};
  std::atomic<int> go_round{0};
  std::atomic<int> waiter_ready{0};
  std::atomic<int> notifier_ready{0};
  std::atomic<bool> stop{false};

  auto spin_until_round = [&](int r) -> bool {
    unsigned spins = 0;
    while(current_round.load(std::memory_order_acquire) < r) {
      if(stop.load(std::memory_order_relaxed)) {
        return false;
      }
      if((++spins & 0x3ffu) == 0) {
        std::this_thread::yield();
      }
    }
    return !stop.load(std::memory_order_relaxed);
  };

  auto spin_until_go = [&](int r) -> bool {
    unsigned spins = 0;
    while(go_round.load(std::memory_order_acquire) < r) {
      if(stop.load(std::memory_order_relaxed)) {
        return false;
      }
      if((++spins & 0x3ffu) == 0) {
        std::this_thread::yield();
      }
    }
    return !stop.load(std::memory_order_relaxed);
  };

  std::vector<std::thread> threads;
  threads.reserve(2 * PAIRS);

  for(int i=0; i<PAIRS; ++i) {
    threads.emplace_back([&, i] {
      Slot& s = *slots[i];

      for(int r=1; ; ++r) {
        if(!spin_until_round(r)) {
          return;
        }

        if(s.pred.load(std::memory_order_relaxed) != 0) {
          fail("predicate was already true before notifier was released");
        }

        s.stage.store(0, std::memory_order_relaxed);
        waiter_ready.fetch_add(1, std::memory_order_release);

        if(!spin_until_go(r)) {
          return;
        }

        s.stage.store(1, std::memory_order_release);
        s.notifier.prepare_wait(0);

        if(s.pred.load(std::memory_order_relaxed) != 0) {
          s.notifier.cancel_wait(0);
          s.stage.store(3, std::memory_order_release);
          s.waiter_done.store(r, std::memory_order_release);
        }
        else {
          s.stage.store(2, std::memory_order_release);
          s.notifier.commit_wait(0);

          if(s.pred.load(std::memory_order_relaxed) == 0) {
            fail("waiter woke although predicate was still false");
          }

          s.stage.store(3, std::memory_order_release);
          s.waiter_done.store(r, std::memory_order_release);
        }
      }
    });
  }

  for(int i=0; i<PAIRS; ++i) {
    threads.emplace_back([&, i] {
      Slot& s = *slots[i];

      for(int r=1; ; ++r) {
        if(!spin_until_round(r)) {
          return;
        }

        notifier_ready.fetch_add(1, std::memory_order_release);

        if(!spin_until_go(r)) {
          return;
        }

        s.pred.store(1, std::memory_order_relaxed);
        s.notifier.notify_one();
        s.notifier_done.store(r, std::memory_order_release);
      }
    });
  }

  auto stop_all = [&] {
    stop.store(true, std::memory_order_release);
    current_round.store(1000000000, std::memory_order_release);
    go_round.store(1000000000, std::memory_order_release);
    for(auto& t : threads) {
      if(t.joinable()) {
        t.join();
      }
    }
  };

  for(int r=1; r<=MAX_ROUNDS; ++r) {
    if(clock::now() + std::chrono::seconds(2) >= deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    waiter_ready.store(0, std::memory_order_relaxed);
    notifier_ready.store(0, std::memory_order_relaxed);

    for(auto& p : slots) {
      p->pred.store(0, std::memory_order_relaxed);
      p->stage.store(0, std::memory_order_relaxed);
    }

    current_round.store(r, std::memory_order_release);

    while(
      waiter_ready.load(std::memory_order_acquire) < PAIRS ||
      notifier_ready.load(std::memory_order_acquire) < PAIRS
    ) {
      if(clock::now() + std::chrono::seconds(1) >= deadline) {
        stop_all();
        return 0;
      }
      std::this_thread::yield();
    }

    std::vector<clock::time_point> suspect_since(PAIRS);
    const auto start = clock::now();

    go_round.store(r, std::memory_order_release);

    for(;;) {
      bool all_done = true;
      for(int i=0; i<PAIRS; ++i) {
        if(
          slots[i]->waiter_done.load(std::memory_order_acquire) != r ||
          slots[i]->notifier_done.load(std::memory_order_acquire) != r
        ) {
          all_done = false;
          break;
        }
      }

      if(all_done) {
        for(int i=0; i<PAIRS; ++i) {
          if(slots[i]->notifier.num_waiters() != 0) {
            fail("waiter count leaked after round completion");
          }
        }
        break;
      }

      const auto now = clock::now();

      if(now - start > std::chrono::milliseconds(20)) {
        for(int i=0; i<PAIRS; ++i) {
          Slot& s = *slots[i];

          const bool stuck_signature =
            s.waiter_done.load(std::memory_order_acquire) != r &&
            s.notifier_done.load(std::memory_order_acquire) == r &&
            s.pred.load(std::memory_order_relaxed) == 1 &&
            s.stage.load(std::memory_order_acquire) == 2 &&
            s.notifier.num_waiters() != 0;

          if(stuck_signature) {
            if(suspect_since[i] == clock::time_point{}) {
              suspect_since[i] = now;
            }
            else if(now - suspect_since[i] > std::chrono::seconds(1)) {
              std::fprintf(
                stderr,
                "slot %d stuck in round %d: stage=%d pred=%d waiters=%zu\n",
                i,
                r,
                s.stage.load(std::memory_order_acquire),
                s.pred.load(std::memory_order_relaxed),
                s.notifier.num_waiters()
              );

              s.notifier.notify_all();

              const auto rescue_deadline = clock::now() + std::chrono::milliseconds(200);
              while(clock::now() < rescue_deadline) {
                if(s.waiter_done.load(std::memory_order_acquire) == r) {
                  fail("lost wakeup: waiter progressed only after rescue notify_all");
                }
                std::this_thread::yield();
              }

              fail("lost wakeup: waiter remained asleep with predicate true");
            }
          }
          else {
            suspect_since[i] = clock::time_point{};
          }
        }
      }

      if(now - start > std::chrono::seconds(4)) {
        for(int i=0; i<PAIRS; ++i) {
          Slot& s = *slots[i];

          if(
            s.waiter_done.load(std::memory_order_acquire) != r &&
            s.notifier_done.load(std::memory_order_acquire) == r &&
            s.pred.load(std::memory_order_relaxed) == 1 &&
            s.notifier.num_waiters() != 0
          ) {
            std::fprintf(
              stderr,
              "slot %d timed out in round %d: stage=%d pred=%d waiters=%zu\n",
              i,
              r,
              s.stage.load(std::memory_order_acquire),
              s.pred.load(std::memory_order_relaxed),
              s.notifier.num_waiters()
            );
            fail("round timed out with a waiter registered after notification");
          }
        }

        for(auto& p : slots) {
          p->notifier.notify_all();
        }

        const auto give_up = clock::now() + std::chrono::milliseconds(250);
        while(clock::now() < give_up) {
          bool recovered = true;
          for(int i=0; i<PAIRS; ++i) {
            if(
              slots[i]->waiter_done.load(std::memory_order_acquire) != r ||
              slots[i]->notifier_done.load(std::memory_order_acquire) != r
            ) {
              recovered = false;
              break;
            }
          }
          if(recovered) {
            break;
          }
          std::this_thread::yield();
        }

        stop.store(true, std::memory_order_release);
        std::exit(0);
      }

      std::this_thread::yield();
    }
  }

  stop_all();
  return 0;
}

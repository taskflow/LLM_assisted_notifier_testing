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
  using clock = std::chrono::steady_clock;

  unsigned hw = std::thread::hardware_concurrency();
  unsigned threads = hw ? hw * 2u : 16u;
  if(threads < 8u) {
    threads = 8u;
  }
  if(threads > 64u) {
    threads = 64u;
  }

  constexpr int MAX_ROUNDS = 100000;
  const auto whole_test_deadline = clock::now() + std::chrono::seconds(22);

  tf::NonblockingNotifier notifier(threads);

  std::atomic<int> round {0};
  std::atomic<int> predicate {0};
  std::atomic<int> notifying {0};
  std::atomic<int> prepared {0};
  std::atomic<int> finished {0};
  std::atomic<bool> stop {false};

  std::vector<std::thread> workers;
  workers.reserve(threads);

  for(unsigned wid = 0; wid < threads; ++wid) {
    workers.emplace_back([&, wid] {
      int seen_round = 0;

      for(;;) {
        int r = 0;
        while((r = round.load(std::memory_order_acquire)) == seen_round) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        seen_round = r;

        if(predicate.load(std::memory_order_seq_cst) != r) {
          notifier.prepare_wait(wid);
          prepared.fetch_add(1, std::memory_order_acq_rel);

          // Small deterministic jitter: enough to vary the prepare/recheck/commit
          // interleaving, but not enough to hide an early-return bug in commit_wait.
          unsigned x = (wid + 1u) * 1103515245u + static_cast<unsigned>(r) * 12345u;
          unsigned spins = (x >> 16) & 63u;
          for(unsigned i = 0; i < spins; ++i) {
            std::atomic_signal_fence(std::memory_order_seq_cst);
          }

          if(predicate.load(std::memory_order_seq_cst) == r) {
            notifier.cancel_wait(wid);
          }
          else {
            notifier.commit_wait(wid);

            if(predicate.load(std::memory_order_seq_cst) != r) {
              if(notifying.load(std::memory_order_seq_cst) != r) {
                fail("commit_wait returned before notification began");
              }

              auto deadline = clock::now() + std::chrono::seconds(1);
              while(predicate.load(std::memory_order_seq_cst) != r) {
                if(clock::now() > deadline) {
                  fail("commit_wait returned but predicate did not become visible");
                }
                std::this_thread::yield();
              }
            }
          }
        }

        finished.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  int last_round = 0;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(clock::now() >= whole_test_deadline) {
      break;
    }

    last_round = r;
    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    predicate.store(0, std::memory_order_seq_cst);
    notifying.store(0, std::memory_order_seq_cst);
    prepared.store(0, std::memory_order_release);
    finished.store(0, std::memory_order_release);

    round.store(r, std::memory_order_release);

    int threshold = 1;
    bool delay_after_threshold = false;

    switch(r & 3) {
      case 1:
        threshold = static_cast<int>(threads);
        delay_after_threshold = true;
        break;
      case 2:
        threshold = static_cast<int>(threads);
        delay_after_threshold = false;
        break;
      case 3:
        threshold = static_cast<int>(threads / 2u);
        if(threshold < 1) {
          threshold = 1;
        }
        delay_after_threshold = false;
        break;
      default:
        threshold = 1;
        delay_after_threshold = false;
        break;
    }

    {
      auto deadline = clock::now() + std::chrono::seconds(5);
      while(prepared.load(std::memory_order_acquire) < threshold) {
        if(clock::now() > deadline) {
          fail("not enough workers reached prepare_wait");
        }
        std::this_thread::yield();
      }
    }

    if(delay_after_threshold) {
      // Let already-prepared waiters fall through the second predicate check
      // and enter commit_wait. A correct notifier will park them until the
      // notification below; an early-return/lost-wakeup bug is exposed here.
      std::this_thread::sleep_for(std::chrono::microseconds(500));
    }

    predicate.store(r, std::memory_order_seq_cst);
    notifying.store(r, std::memory_order_seq_cst);
    notifier.notify_all();

    {
      auto deadline = clock::now() + std::chrono::seconds(5);
      while(finished.load(std::memory_order_acquire) < static_cast<int>(threads)) {
        if(clock::now() > deadline) {
          fail("round did not finish after notification; possible lost wakeup");
        }
        std::this_thread::yield();
      }
    }

    if(notifier.num_waiters() != 0) {
      fail("round finished with committed waiters still registered");
    }
  }

  stop.store(true, std::memory_order_release);
  round.store(last_round + 1, std::memory_order_release);

  for(auto& t : workers) {
    t.join();
  }

  return 0;
}

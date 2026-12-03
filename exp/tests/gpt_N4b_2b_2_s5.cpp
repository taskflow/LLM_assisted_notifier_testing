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

inline void burn(unsigned n) {
  for(unsigned i = 0; i < n; ++i) {
#if defined(__x86_64__) || defined(__i386__)
    asm volatile("pause" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
  }
}

void main_delay_for_round(int r) {
  switch(r & 7) {
    case 0:
      break;                         // notifier races immediately with prepare_wait
    case 1:
      burn(80);
      break;
    case 2:
      burn(700);
      break;
    case 3:
      std::this_thread::yield();
      break;
    case 4:
      burn(5000);
      break;
    case 5:
      std::this_thread::sleep_for(std::chrono::microseconds(1));
      break;
    case 6:
      std::this_thread::sleep_for(std::chrono::microseconds(50));
      break;
    default:
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      break;                         // forces already-committed/parking waiters
  }
}

void waiter_jitter(size_t id, int r) {
  unsigned x = static_cast<unsigned>(r) * 1103515245u
             + static_cast<unsigned>(id) * 12345u
             + 0x9e3779b9u;
  burn((x >> 16) & 127u);
  if(((r + static_cast<int>(id)) % 23) == 0) {
    std::this_thread::yield();
  }
}

void wait_for_counter(
  std::atomic<int>& counter,
  int target,
  const char* why
) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  unsigned spins = 0;

  while(counter.load(std::memory_order_acquire) < target) {
    if(std::chrono::steady_clock::now() > deadline) {
      fail(why);
    }

    if(spins++ < 2000) {
      std::this_thread::yield();
    }
    else {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }
}

}  // namespace

int main() {

  unsigned hc = std::thread::hardware_concurrency();
  unsigned T = hc ? hc * 2u : 8u;
  if(T < 8u) {
    T = 8u;
  }
  if(T > 32u) {
    T = 32u;
  }

  constexpr int MAX_ROUNDS = 10000;
  const auto global_start = std::chrono::steady_clock::now();
  const auto latest_new_round = global_start + std::chrono::seconds(20);

  tf::NonblockingNotifier notifier(T);

  std::atomic<int> start_round {0};
  std::atomic<int> at_gate {0};
  std::atomic<int> completed {0};
  std::atomic<unsigned long long> seq {0};
  std::atomic<bool> stop {false};

  std::fprintf(stderr, "threads=%u max_rounds=%d\n", T, MAX_ROUNDS);
  std::fflush(stderr);

  std::vector<std::thread> threads;
  threads.reserve(T);

  for(unsigned tid = 0; tid < T; ++tid) {
    threads.emplace_back([&, tid] {

      for(int r = 1; r <= MAX_ROUNDS; ++r) {

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        at_gate.fetch_add(1, std::memory_order_acq_rel);

        while(start_round.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        const unsigned long long wanted = static_cast<unsigned long long>(r);

        if(seq.load(std::memory_order_acquire) < wanted) {
          waiter_jitter(tid, r);

          notifier.prepare_wait(tid);

          if(seq.load(std::memory_order_acquire) < wanted) {
            notifier.commit_wait(tid);

            if(seq.load(std::memory_order_acquire) < wanted) {
              fail("commit_wait returned before the predicate became true");
            }
          }
          else {
            notifier.cancel_wait(tid);
          }
        }

        if(seq.load(std::memory_order_acquire) < wanted) {
          fail("worker completed a round while the predicate was still false");
        }

        completed.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  int rounds_run = 0;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {

    if(std::chrono::steady_clock::now() > latest_new_round) {
      break;
    }

    wait_for_counter(
      at_gate,
      r * static_cast<int>(T),
      "not all workers reached the next round gate"
    );

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    start_round.store(r, std::memory_order_release);
    start_round.notify_all();

    main_delay_for_round(r);

    seq.store(static_cast<unsigned long long>(r), std::memory_order_release);
    notifier.notify_all();

    wait_for_counter(
      completed,
      r * static_cast<int>(T),
      "round did not complete; likely lost wakeup"
    );

    rounds_run = r;
  }

  stop.store(true, std::memory_order_release);
  start_round.store(MAX_ROUNDS + 1, std::memory_order_release);
  start_round.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  std::fprintf(stderr, "completed_rounds=%d\n", rounds_run);
  return 0;
}

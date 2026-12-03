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

using clock_type = std::chrono::steady_clock;

int choose_thread_count() {
  unsigned hw = std::thread::hardware_concurrency();
  int n = hw ? static_cast<int>(hw) * 2 : 8;
  if(n < 4) {
    n = 4;
  }
  if(n > 32) {
    n = 32;
  }
  return n;
}

void polite_spin(int& spins) {
  ++spins;
  if((spins & 255) == 0) {
    std::this_thread::yield();
  }
  if((spins & 4095) == 0) {
    std::this_thread::sleep_for(std::chrono::microseconds(20));
  }
}

void wait_counter_at_least(
  std::atomic<int>& counter,
  int target,
  const char* timeout_reason,
  clock_type::time_point deadline,
  std::memory_order order
) {
  int spins = 0;
  while(counter.load(order) < target) {
    if(clock_type::now() >= deadline) {
      fail(timeout_reason);
    }
    polite_spin(spins);
  }
}

clock_type::time_point phase_deadline(clock_type::time_point hard_deadline) {
  auto now = clock_type::now();
  auto d = now + std::chrono::seconds(3);
  return d < hard_deadline ? d : hard_deadline;
}

}  // namespace

int main() {
  const int N = choose_thread_count();
  const int MAX_ROUNDS = 20000;

  tf::AtomicNotifier notifier(static_cast<size_t>(N));

  std::vector<std::atomic<int>> predicate(static_cast<size_t>(N));
  for(int i = 0; i < N; ++i) {
    predicate[static_cast<size_t>(i)].store(0, std::memory_order_relaxed);
  }

  std::atomic<int> round_start {0};
  std::atomic<int> commit_round {0};
  std::atomic<int> arrived {0};
  std::atomic<int> done {0};
  std::atomic<int> stop {0};

  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(N));

  for(int id = 0; id < N; ++id) {
    threads.emplace_back([&, id] {
      for(int r = 1;; ++r) {
        int spins = 0;
        while(round_start.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          polite_spin(spins);
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        if(round_start.load(std::memory_order_relaxed) != r) {
          fail("round sequencing error");
        }

        if(predicate[static_cast<size_t>(id)].load(std::memory_order_acquire) != 0) {
          fail("predicate was true at start of round");
        }

        notifier.prepare_wait(static_cast<size_t>(id));

        if(((r + id) & 7) == 0) {
          std::this_thread::yield();
        }

        if(predicate[static_cast<size_t>(id)].load(std::memory_order_acquire) != 0) {
          notifier.cancel_wait(static_cast<size_t>(id));
          fail("predicate changed before controlled notify point");
        }

        arrived.fetch_add(1, std::memory_order_relaxed);

        spins = 0;
        while(commit_round.load(std::memory_order_relaxed) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          polite_spin(spins);
        }

        notifier.commit_wait(static_cast<size_t>(id));

        if(predicate[static_cast<size_t>(id)].load(std::memory_order_acquire) == 0) {
          fail("commit_wait returned while predicate was still false");
        }

        done.fetch_add(1, std::memory_order_release);
      }
    });
  }

  const auto start_time = clock_type::now();
  const auto success_cutoff = start_time + std::chrono::seconds(20);
  const auto hard_deadline = start_time + std::chrono::seconds(24);

  int completed_rounds = 0;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(clock_type::now() >= success_cutoff) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    arrived.store(0, std::memory_order_relaxed);
    done.store(0, std::memory_order_relaxed);

    for(int i = 0; i < N; ++i) {
      predicate[static_cast<size_t>(i)].store(0, std::memory_order_release);
    }

    round_start.store(r, std::memory_order_release);

    wait_counter_at_least(
      arrived,
      N,
      "timeout waiting for waiters to enter the pre-commit window",
      phase_deadline(hard_deadline),
      std::memory_order_relaxed
    );

    for(int i = 0; i < N; ++i) {
      predicate[static_cast<size_t>(i)].store(1, std::memory_order_release);
    }

    notifier.notify_all();

    if((r & 1) == 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    else {
      for(int k = 0; k < 8; ++k) {
        std::this_thread::yield();
      }
    }

    commit_round.store(r, std::memory_order_relaxed);

    wait_counter_at_least(
      done,
      N,
      "timeout waiting for waiters after notify_all; possible lost wakeup",
      phase_deadline(hard_deadline),
      std::memory_order_acquire
    );

    if(notifier.num_waiters() != 0) {
      fail("notifier waiter count did not return to zero");
    }

    completed_rounds = r;
  }

  (void)completed_rounds;

  stop.store(1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier still has waiters at test end");
  }

  return 0;
}

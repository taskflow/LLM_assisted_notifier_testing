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

bool wait_eq_until(
  std::atomic<int>& value,
  int expected,
  clock_type::time_point deadline
) {
  while(value.load(std::memory_order_acquire) != expected) {
    if(clock_type::now() >= deadline) {
      return false;
    }
    std::this_thread::yield();
  }
  return true;
}

void timing_skew(int seq) {
  switch(seq & 7) {
    case 0:
      break;
    case 1:
      for(int i = 0; i < 100; ++i) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
      break;
    case 2:
      for(int i = 0; i < 1000; ++i) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
      break;
    case 3:
      std::this_thread::yield();
      break;
    case 4:
      std::this_thread::sleep_for(std::chrono::microseconds(1));
      break;
    case 5:
      std::this_thread::yield();
      std::this_thread::yield();
      break;
    case 6:
      for(int i = 0; i < 10000; ++i) {
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
      break;
    case 7:
      std::this_thread::sleep_for(std::chrono::microseconds(5));
      break;
  }
}

}  // namespace

int main() {
  constexpr int ROUNDS = 300;
  constexpr int TRIALS_PER_ROUND = 100;

  unsigned hc = std::thread::hardware_concurrency();
  size_t churners_count = hc ? static_cast<size_t>(hc) * 2 : 8;
  if(churners_count < 4) {
    churners_count = 4;
  }
  if(churners_count > 32) {
    churners_count = 32;
  }

  const auto global_deadline = clock_type::now() + std::chrono::seconds(23);

  auto* notifier = new tf::AtomicNotifier(churners_count + 1);

  std::atomic<bool> stop_churners_flag{false};
  std::atomic<bool> stop_workers{false};

  std::atomic<int> start_seq{0};
  std::atomic<int> prepared_seq{0};
  std::atomic<int> commit_seq{0};
  std::atomic<int> entering_seq{0};
  std::atomic<int> completed_seq{0};

  std::atomic<int> notify_seq{0};
  std::atomic<int> notify_done_seq{0};

  std::vector<std::thread> churners;
  churners.reserve(churners_count);

  for(size_t i = 0; i < churners_count; ++i) {
    churners.emplace_back([&, idx = i + 1] {
      while(!stop_churners_flag.load(std::memory_order_relaxed)) {
        notifier->prepare_wait(idx);
        notifier->cancel_wait(idx);
      }
    });
  }

  std::thread waiter([&] {
    int last = 0;

    while(true) {
      int s = start_seq.load(std::memory_order_acquire);
      while(s == last) {
        if(stop_workers.load(std::memory_order_acquire)) {
          return;
        }
        std::this_thread::yield();
        s = start_seq.load(std::memory_order_acquire);
      }

      if(stop_workers.load(std::memory_order_acquire)) {
        return;
      }

      notifier->prepare_wait(0);
      prepared_seq.store(s, std::memory_order_release);

      while(commit_seq.load(std::memory_order_acquire) != s) {
        if(stop_workers.load(std::memory_order_acquire)) {
          notifier->cancel_wait(0);
          return;
        }
        std::this_thread::yield();
      }

      entering_seq.store(s, std::memory_order_release);
      notifier->commit_wait(0);
      completed_seq.store(s, std::memory_order_release);

      last = s;
    }
  });

  std::thread notifier_thread([&] {
    int last = 0;

    while(true) {
      int s = notify_seq.load(std::memory_order_acquire);
      while(s == last) {
        if(stop_workers.load(std::memory_order_acquire)) {
          return;
        }
        std::this_thread::yield();
        s = notify_seq.load(std::memory_order_acquire);
      }

      if(stop_workers.load(std::memory_order_acquire)) {
        return;
      }

      notifier->notify_one();
      notify_done_seq.store(s, std::memory_order_release);
      last = s;
    }
  });

  bool churners_joined = false;

  auto stop_and_join_churners = [&] {
    if(!churners_joined) {
      stop_churners_flag.store(true, std::memory_order_release);
      for(auto& t : churners) {
        t.join();
      }
      churners_joined = true;
    }
  };

  auto clean_shutdown = [&] {
    stop_and_join_churners();

    stop_workers.store(true, std::memory_order_release);
    start_seq.fetch_add(1, std::memory_order_release);
    commit_seq.fetch_add(1, std::memory_order_release);
    notify_seq.fetch_add(1, std::memory_order_release);

    notifier->notify_all();

    if(waiter.joinable()) {
      waiter.join();
    }
    if(notifier_thread.joinable()) {
      notifier_thread.join();
    }

    delete notifier;
  };

  int seq = 0;

  for(int round = 1; round <= ROUNDS; ++round) {
    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    for(int trial = 0; trial < TRIALS_PER_ROUND; ++trial) {
      if(clock_type::now() >= global_deadline) {
        clean_shutdown();
        return 0;
      }

      ++seq;

      start_seq.store(seq, std::memory_order_release);

      if(!wait_eq_until(
           prepared_seq,
           seq,
           clock_type::now() + std::chrono::seconds(2)
         )) {
        clean_shutdown();
        fail("waiter did not reach prepared state");
      }

      if(notifier->num_waiters() == 0) {
        clean_shutdown();
        fail("prepare_wait did not publish a waiter");
      }

      // Start notify_one first, then let the waiter enter commit_wait while
      // notify_one is likely still inside its wake/CAS sequence.  The varying
      // delay avoids testing only one fixed scheduler interleaving.
      notify_seq.store(seq, std::memory_order_release);
      timing_skew(seq);
      commit_seq.store(seq, std::memory_order_release);

      if(!wait_eq_until(
           notify_done_seq,
           seq,
           clock_type::now() + std::chrono::milliseconds(200)
         )) {
        // Heavy waiter-count churn can delay a CAS loop.  Stop the churn before
        // deciding anything is wrong.
        stop_and_join_churners();

        if(!wait_eq_until(
             notify_done_seq,
             seq,
             clock_type::now() + std::chrono::seconds(2)
           )) {
          notifier->notify_all();
          clean_shutdown();
          fail("notify_one did not return after contention stopped");
        }
      }

      if(completed_seq.load(std::memory_order_acquire) != seq) {
        if(!wait_eq_until(
             completed_seq,
             seq,
             clock_type::now() + std::chrono::milliseconds(200)
           )) {
          // Remove scheduling noise and waiter-count churn before accusing the
          // notifier.  A correct implementation should not need another
          // notification once notify_one has returned and advanced the epoch.
          stop_and_join_churners();

          if(!wait_eq_until(
               completed_seq,
               seq,
               clock_type::now() + std::chrono::seconds(1)
             )) {
            const bool had_entered =
              entering_seq.load(std::memory_order_acquire) == seq;

            notifier->notify_all();

            if(wait_eq_until(
                 completed_seq,
                 seq,
                 clock_type::now() + std::chrono::seconds(1)
               )) {
              if(had_entered) {
                clean_shutdown();
                fail("commit_wait required a second notification after notify_one returned");
              }
              else {
                clean_shutdown();
                return 0;
              }
            }

            clean_shutdown();
            fail("commit_wait remained blocked after notify_one returned");
          }

          clean_shutdown();
          return 0;
        }
      }

      if(notifier->num_waiters() == 0 && !churners_joined) {
        // This is not an error; with churners running the count is allowed to
        // momentarily be zero.  The branch merely prevents the optimizer from
        // treating num_waiters as unused in this stress path.
        std::atomic_signal_fence(std::memory_order_seq_cst);
      }
    }
  }

  clean_shutdown();
  return 0;
}

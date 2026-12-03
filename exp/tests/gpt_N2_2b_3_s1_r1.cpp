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

// The earlier test always notified while the waiter was still a prewaiter.
// That is a valid, explicitly handled path and does not exercise the much
// narrower race where a waiter has been linked into the waiter stack but has
// not yet executed the atomic wait.  This white-box helper lets the test notify
// as soon as that stack transition is visible.
//
// In the supplied implementation _state is the first data member.  If this
// assumption ever stops being true, the timed fallback still performs a valid
// notification, just with less race amplification.
uint64_t raw_state(tf::NonblockingNotifier& notifier) {
  auto* p = reinterpret_cast<std::atomic<uint64_t>*>(&notifier);
  return p->load(std::memory_order_seq_cst);
}

bool stack_nonempty(uint64_t s) {
  return (s & tf::NonblockingNotifier::STACK_MASK) !=
         tf::NonblockingNotifier::STACK_MASK;
}

uint64_t prewait_count(uint64_t s) {
  return (s & tf::NonblockingNotifier::PREWAITER_MASK) >>
         tf::NonblockingNotifier::PREWAITER_SHIFT;
}

}  // namespace

int main() {
  constexpr int WAITERS = 128;
  constexpr int MAX_ROUNDS = 1000000;

  const auto global_deadline = clock_type::now() + std::chrono::seconds(23);

  tf::NonblockingNotifier notifier(WAITERS);

  std::atomic<int> current_round {0};
  std::atomic<int> ready {0};
  std::atomic<int> done {0};
  std::atomic<bool> predicate {false};
  std::atomic<bool> go {false};

  std::vector<std::thread> threads;
  threads.reserve(WAITERS);

  for(int wid = 0; wid < WAITERS; ++wid) {
    threads.emplace_back([&, wid] {
      int local_round = 0;

      for(;;) {
        int r = current_round.load(std::memory_order_acquire);
        while(r == local_round) {
          std::this_thread::yield();
          r = current_round.load(std::memory_order_acquire);
        }

        if(r < 0) {
          return;
        }

        local_round = r;

        if(predicate.load(std::memory_order_acquire)) {
          fail("predicate unexpectedly true before prepare_wait");
        }

        notifier.prepare_wait(static_cast<size_t>(wid));

        if(predicate.load(std::memory_order_acquire)) {
          notifier.cancel_wait(static_cast<size_t>(wid));
          fail("predicate changed before controlled notification");
        }

        ready.fetch_add(1, std::memory_order_acq_rel);

        while(!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }

        notifier.commit_wait(static_cast<size_t>(wid));

        if(!predicate.load(std::memory_order_acquire)) {
          fail("commit_wait returned before the notified predicate became true");
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  for(int round = 0; round < MAX_ROUNDS; ++round) {
    if(clock_type::now() + std::chrono::seconds(3) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    ready.store(0, std::memory_order_release);
    done.store(0, std::memory_order_release);
    predicate.store(false, std::memory_order_release);
    go.store(false, std::memory_order_release);

    current_round.store(round + 1, std::memory_order_release);

    auto deadline = clock_type::now() + std::chrono::seconds(2);
    if(deadline > global_deadline) {
      deadline = global_deadline;
    }

    while(ready.load(std::memory_order_acquire) != WAITERS) {
      if(clock_type::now() >= deadline) {
        fail("waiters did not all reach the prepare_wait to commit_wait window");
      }
      std::this_thread::yield();
    }

    // All waiters have prepared and rechecked the predicate as false.  Now make
    // the predicate true, release the waiters into commit_wait, and notify at a
    // time chosen to hit the transition from "linked on the stack" to "actually
    // parked".  A correct implementation must not lose notifications delivered
    // in this interval.
    predicate.store(true, std::memory_order_release);
    go.store(true, std::memory_order_release);

    const bool notify_all_case = (round % 2 == 0);
    const auto poll_until = clock_type::now() + std::chrono::milliseconds(50);

    uint64_t observed = raw_state(notifier);
    size_t spins = 0;

    for(;;) {
      observed = raw_state(notifier);

      if(notify_all_case) {
        // notify_all wakes the committed stack immediately while also advancing
        // all remaining prewaiters.  Calling it as soon as any stack entry
        // appears maximizes the chance of catching a not-yet-parked waiter.
        if(stack_nonempty(observed)) {
          break;
        }
      }
      else {
        // For notify_one, wait until no prewaiters remain; otherwise notify_one
        // is specified to consume prewaiters before popping the stack.  The last
        // committer has just made the prewait count zero, which gives a useful
        // race window against its park operation.
        if(stack_nonempty(observed) && prewait_count(observed) == 0) {
          break;
        }
      }

      if(clock_type::now() >= poll_until) {
        // Valid fallback: less likely to hit the race, but keeps the test
        // bounded and correct.
        break;
      }

      if((++spins & 0x3f) == 0) {
        std::this_thread::yield();
      }
    }

    if(notify_all_case) {
      notifier.notify_all();
    }
    else {
      for(int i = 0; i < WAITERS; ++i) {
        notifier.notify_one();
      }
    }

    while(done.load(std::memory_order_acquire) != WAITERS) {
      if(clock_type::now() >= deadline) {
        if(notify_all_case) {
          fail("notification was lost while a committed waiter was racing to park");
        }
        else {
          fail("notify_one lost a wakeup while committed waiters were racing to park");
        }
      }
      std::this_thread::yield();
    }
  }

  current_round.store(-1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  return 0;
}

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

#include <cstring>
#include <sys/syscall.h>
#include <unistd.h>

namespace {

using Clock = std::chrono::steady_clock;

constexpr size_t NWAITERS = 16;
constexpr int MAX_ROUNDS = 1000;

long linux_tid() {
  return static_cast<long>(::syscall(SYS_gettid));
}

bool read_task_state(long tid, char& state) {
  char path[128];
  std::snprintf(path, sizeof(path), "/proc/self/task/%ld/stat", tid);

  FILE* f = std::fopen(path, "r");
  if(!f) {
    return false;
  }

  char buf[1024];
  const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
  std::fclose(f);

  if(n == 0) {
    return false;
  }

  buf[n] = '\0';

  // /proc/<pid>/stat format begins:
  //   pid (comm) state ...
  // The comm field may contain spaces or parentheses, so parse from the last ')'.
  char* rparen = std::strrchr(buf, ')');
  if(!rparen || rparen[1] != ' ' || rparen[2] == '\0') {
    return false;
  }

  state = rparen[2];
  return true;
}

bool is_sleeping_state(char s) {
  return s == 'S' || s == 'D';
}

bool all_tids_known(const std::vector<std::atomic<long>>& tids) {
  for(const auto& tid : tids) {
    if(tid.load(std::memory_order_acquire) == 0) {
      return false;
    }
  }
  return true;
}

bool all_waiters_sleeping(const std::vector<std::atomic<long>>& tids) {
  for(const auto& tid_atomic : tids) {
    const long tid = tid_atomic.load(std::memory_order_acquire);
    if(tid == 0) {
      return false;
    }

    char state = 0;
    if(!read_task_state(tid, state)) {
      return false;
    }

    if(!is_sleeping_state(state)) {
      return false;
    }
  }
  return true;
}

void short_pause() {
  std::this_thread::sleep_for(std::chrono::microseconds(100));
}

void run_round(int round) {
  std::fprintf(stderr, "ROUND %d\n", round);
  std::fflush(stderr);

  tf::AtomicNotifier notifier(NWAITERS);

  std::vector<std::thread> threads;
  threads.reserve(NWAITERS);

  std::vector<std::atomic<long>> tids(NWAITERS);

  std::atomic<int> prepared{0};
  std::atomic<int> committing{0};
  std::atomic<int> awakened{0};
  std::atomic<bool> go{false};

  for(size_t i = 0; i < NWAITERS; ++i) {
    threads.emplace_back([&, i] {
      tids[i].store(linux_tid(), std::memory_order_release);

      notifier.prepare_wait(i);

      prepared.fetch_add(1, std::memory_order_acq_rel);

      while(!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }

      // This is the last observable point before entering commit_wait.
      committing.fetch_add(1, std::memory_order_acq_rel);

      notifier.commit_wait(i);

      // AtomicNotifier's waiter count is explicit; remove this waiter after wake.
      notifier.cancel_wait(i);

      awakened.fetch_add(1, std::memory_order_acq_rel);
    });
  }

  {
    const auto deadline = Clock::now() + std::chrono::seconds(4);

    while(Clock::now() < deadline) {
      if(awakened.load(std::memory_order_acquire) != 0) {
        fail("a waiter woke before any notification");
      }

      if(all_tids_known(tids) &&
         prepared.load(std::memory_order_acquire) == static_cast<int>(NWAITERS) &&
         notifier.num_waiters() == NWAITERS) {
        break;
      }

      short_pause();
    }

    if(!all_tids_known(tids)) {
      fail("not all waiter thread ids became visible");
    }

    if(prepared.load(std::memory_order_acquire) != static_cast<int>(NWAITERS)) {
      fail("not all waiters reached prepare_wait");
    }

    if(notifier.num_waiters() != NWAITERS) {
      fail("notifier did not record the expected number of prepared waiters");
    }
  }

  go.store(true, std::memory_order_release);

  {
    const auto deadline = Clock::now() + std::chrono::seconds(4);

    while(Clock::now() < deadline) {
      if(awakened.load(std::memory_order_acquire) != 0) {
        fail("a waiter woke before notification while committing");
      }

      if(committing.load(std::memory_order_acquire) == static_cast<int>(NWAITERS) &&
         all_waiters_sleeping(tids)) {
        break;
      }

      short_pause();
    }

    if(committing.load(std::memory_order_acquire) != static_cast<int>(NWAITERS)) {
      fail("not all waiters attempted commit_wait");
    }

    if(!all_waiters_sleeping(tids)) {
      fail("could not force all waiters into the committed sleeping state");
    }

    if(awakened.load(std::memory_order_acquire) != 0) {
      fail("a waiter woke before notification");
    }
  }

  // Exercise both notify_all and repeated notify_one.  In either case, exactly
  // NWAITERS waiters are expected to return from commit_wait.
  if((round & 1) == 0) {
    notifier.notify_all();
  }
  else {
    for(size_t i = 0; i < NWAITERS; ++i) {
      notifier.notify_one();
    }
  }

  {
    const auto deadline = Clock::now() + std::chrono::seconds(4);

    while(Clock::now() < deadline) {
      const int got = awakened.load(std::memory_order_acquire);

      if(got > static_cast<int>(NWAITERS)) {
        fail("more waiters woke than expected");
      }

      if(got == static_cast<int>(NWAITERS)) {
        break;
      }

      short_pause();
    }

    const int got = awakened.load(std::memory_order_acquire);
    if(got != static_cast<int>(NWAITERS)) {
      std::fprintf(
        stderr,
        "expected %zu waiters to wake, observed %d\n",
        NWAITERS,
        got
      );
      fail("lost wakeup or deadlock after notification");
    }
  }

  for(auto& t : threads) {
    t.join();
  }

  if(awakened.load(std::memory_order_acquire) != static_cast<int>(NWAITERS)) {
    fail("final awakened count is not exactly the expected count");
  }

  if(notifier.num_waiters() != 0) {
    fail("waiter count did not return to zero");
  }
}

}  // namespace

int main() {
  const auto stop = Clock::now() + std::chrono::seconds(16);

  for(int round = 1; round <= MAX_ROUNDS; ++round) {
    if(Clock::now() >= stop) {
      break;
    }
    run_round(round);
  }

  return 0;
}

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

#include <csignal>
#include <pthread.h>

namespace {

std::atomic<unsigned> signal_sink {0};

extern "C" void widen_window_handler(int) {
  // Keep the handler simple.  The volatile loop is intentional: if the signal
  // interrupts the notifier after its internal notify_one but before the epoch
  // CAS, this makes that otherwise tiny interval much larger.
  volatile unsigned x = signal_sink.load(std::memory_order_relaxed);
  for(unsigned i=0; i<20000; ++i) {
    x = x * 1664525u + 1013904223u + i;
  }
  signal_sink.store(x, std::memory_order_relaxed);
}

inline void spin_pause() {
  std::this_thread::yield();
}

struct Attempt {
  tf::AtomicNotifier notifier;
  std::atomic<bool> predicate {false};
  std::atomic<bool> about_to_commit {false};
  std::atomic<bool> inside_notify {false};
  std::atomic<bool> notify_returned {false};
  std::atomic<bool> waiter_done {false};
  pthread_t notifier_thread {};

  Attempt() : notifier(1) {}
};

void waiter_thread(Attempt* a) {
  a->notifier.prepare_wait(0);

  if(a->predicate.load(std::memory_order_acquire)) {
    a->notifier.cancel_wait(0);
    a->waiter_done.store(true, std::memory_order_release);
    return;
  }

  a->about_to_commit.store(true, std::memory_order_release);

  a->notifier.commit_wait(0);

  if(!a->predicate.load(std::memory_order_acquire)) {
    fail("commit_wait returned while predicate was still false");
  }

  a->waiter_done.store(true, std::memory_order_release);
}

void notifier_thread(Attempt* a) {
  while(!a->about_to_commit.load(std::memory_order_acquire)) {
    spin_pause();
  }

  a->predicate.store(true, std::memory_order_release);

  a->inside_notify.store(true, std::memory_order_release);
  a->notifier.notify_one();
  a->inside_notify.store(false, std::memory_order_release);

  a->notify_returned.store(true, std::memory_order_release);
}

void signaler_thread(Attempt* a) {
  while(!a->about_to_commit.load(std::memory_order_acquire)) {
    spin_pause();
  }

  while(!a->inside_notify.load(std::memory_order_acquire) &&
        !a->notify_returned.load(std::memory_order_acquire)) {
    spin_pause();
  }

  // Send a bounded burst directly to the notifier thread while it is inside
  // notify_one.  The bound prevents signal storms from turning the test into
  // a hang on correct implementations.
  for(unsigned n=0; n<512 &&
      a->inside_notify.load(std::memory_order_acquire); ++n) {
    pthread_kill(a->notifier_thread, SIGUSR1);
    if((n & 7u) == 7u) {
      std::this_thread::yield();
    }
  }
}

}  // namespace

int main() {
  struct sigaction sa;
  sa.sa_handler = widen_window_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  if(sigaction(SIGUSR1, &sa, nullptr) != 0) {
    fail("sigaction failed");
  }

  const unsigned hc0 = std::thread::hardware_concurrency();
  const unsigned hc = hc0 == 0 ? 4 : hc0;

  // Several independent lanes per round increase the number of vulnerable
  // notify_one/commit_wait overlaps without relying on unbounded loops.
  const unsigned lanes = hc < 2 ? 2 : (hc > 8 ? 8 : hc);

  const int max_rounds = 5000;
  const auto global_deadline = std::chrono::steady_clock::now() +
                               std::chrono::seconds(22);

  for(int round=1; round<=max_rounds; ++round) {
    if(std::chrono::steady_clock::now() >= global_deadline) {
      return 0;
    }

    std::fprintf(stderr, "ROUND %d\n", round);
    std::fflush(stderr);

    std::vector<Attempt*> attempts;
    std::vector<std::thread> waiters;
    std::vector<std::thread> notifiers;
    std::vector<std::thread> signalers;

    attempts.reserve(lanes);
    waiters.reserve(lanes);
    notifiers.reserve(lanes);
    signalers.reserve(lanes);

    for(unsigned i=0; i<lanes; ++i) {
      Attempt* a = new Attempt;
      attempts.push_back(a);

      waiters.emplace_back(waiter_thread, a);
      notifiers.emplace_back(notifier_thread, a);
      a->notifier_thread = notifiers.back().native_handle();
      signalers.emplace_back(signaler_thread, a);
    }

    for(auto& t : signalers) {
      t.join();
    }

    for(auto& t : notifiers) {
      t.join();
    }

    const auto wake_deadline = std::chrono::steady_clock::now() +
                               std::chrono::milliseconds(250);

    bool all_done = false;
    while(std::chrono::steady_clock::now() < wake_deadline) {
      all_done = true;
      for(Attempt* a : attempts) {
        if(!a->waiter_done.load(std::memory_order_acquire)) {
          all_done = false;
          break;
        }
      }
      if(all_done) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    for(Attempt* a : attempts) {
      if(!a->waiter_done.load(std::memory_order_acquire)) {
        if(a->predicate.load(std::memory_order_acquire) &&
           a->notify_returned.load(std::memory_order_acquire) &&
           a->notifier.num_waiters() != 0) {
          fail("lost wakeup: notify_one returned but waiter remained blocked");
        }
        fail("waiter did not finish after notification");
      }
    }

    for(auto& t : waiters) {
      t.join();
    }

    for(Attempt* a : attempts) {
      if(a->notifier.num_waiters() != 0) {
        fail("waiter count leaked after successful wake");
      }
      delete a;
    }
  }

  return 0;
}

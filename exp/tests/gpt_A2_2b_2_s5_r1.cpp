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

volatile std::sig_atomic_t signal_sink = 1;

extern "C" void widen_window_handler(int) {
  // If this signal lands after the notifier's internal atomic::notify_one
  // but before the epoch CAS, this delay gives the awakened waiter time to
  // observe the unchanged epoch and go back to sleep.
  unsigned x = static_cast<unsigned>(signal_sink);
  for(unsigned i=0; i<120000; ++i) {
    x = x * 1664525u + 1013904223u + i;
  }
  signal_sink = static_cast<std::sig_atomic_t>(x);
}

inline void spin_pause() {
  std::this_thread::yield();
}

struct Lane {
  tf::AtomicNotifier notifier;

  std::atomic<bool> predicate {false};
  std::atomic<bool> stop {false};

  // phase == 0: lane idle / ready for next attempt
  // phase == 1: waiter has prepared and is committing/blocked
  std::atomic<unsigned> phase {0};

  std::atomic<bool> inside_notify {false};
  std::atomic<bool> notify_returned {false};
  std::atomic<bool> notifier_ready {false};

  std::atomic<uint64_t> notify_seq {0};
  std::atomic<uint64_t> completed {0};

  pthread_t notifier_thread {};

  Lane() : notifier(1) {}
};

void waiter_loop(Lane* lane) {
  while(!lane->stop.load(std::memory_order_acquire)) {
    while(lane->phase.load(std::memory_order_acquire) != 0) {
      if(lane->stop.load(std::memory_order_acquire)) {
        return;
      }
      spin_pause();
    }

    if(lane->stop.load(std::memory_order_acquire)) {
      return;
    }

    lane->predicate.store(false, std::memory_order_release);
    lane->notify_returned.store(false, std::memory_order_release);
    lane->inside_notify.store(false, std::memory_order_release);

    lane->notifier.prepare_wait(0);

    if(lane->predicate.load(std::memory_order_acquire)) {
      lane->notifier.cancel_wait(0);
      continue;
    }

    lane->phase.store(1, std::memory_order_release);

    lane->notifier.commit_wait(0);

    if(!lane->predicate.load(std::memory_order_acquire)) {
      fail("commit_wait returned while predicate was still false");
    }

    if(lane->stop.load(std::memory_order_acquire)) {
      return;
    }

    while(!lane->notify_returned.load(std::memory_order_acquire)) {
      if(lane->stop.load(std::memory_order_acquire)) {
        return;
      }
      spin_pause();
    }

    if(lane->notifier.num_waiters() != 0) {
      fail("waiter count leaked after commit_wait returned");
    }

    lane->completed.fetch_add(1, std::memory_order_relaxed);
    lane->phase.store(0, std::memory_order_release);
  }
}

void notifier_loop(Lane* lane) {
  lane->notifier_thread = pthread_self();
  lane->notifier_ready.store(true, std::memory_order_release);

  while(!lane->stop.load(std::memory_order_acquire)) {
    while(lane->phase.load(std::memory_order_acquire) != 1) {
      if(lane->stop.load(std::memory_order_acquire)) {
        return;
      }
      spin_pause();
    }

    if(lane->stop.load(std::memory_order_acquire)) {
      return;
    }

    // Unlike the original test, deliberately give the waiter time to enter
    // atomic::wait before notifying.  The lost wake then occurs when the
    // internal notify wakes the waiter, but the epoch is not advanced until
    // after the waiter has gone back to sleep.
    std::this_thread::sleep_for(std::chrono::microseconds(30));

    if(lane->stop.load(std::memory_order_acquire)) {
      return;
    }

    lane->predicate.store(true, std::memory_order_release);

    lane->notify_seq.fetch_add(1, std::memory_order_acq_rel);
    lane->inside_notify.store(true, std::memory_order_release);

    lane->notifier.notify_one();

    lane->inside_notify.store(false, std::memory_order_release);
    lane->notify_returned.store(true, std::memory_order_release);

    while(lane->phase.load(std::memory_order_acquire) == 1) {
      if(lane->stop.load(std::memory_order_acquire)) {
        return;
      }
      spin_pause();
    }
  }
}

void signaler_loop(Lane* lane) {
  while(!lane->notifier_ready.load(std::memory_order_acquire)) {
    if(lane->stop.load(std::memory_order_acquire)) {
      return;
    }
    spin_pause();
  }

  uint64_t seen = lane->notify_seq.load(std::memory_order_acquire);

  while(!lane->stop.load(std::memory_order_acquire)) {
    const uint64_t seq = lane->notify_seq.load(std::memory_order_acquire);

    if(seq != seen || lane->inside_notify.load(std::memory_order_acquire)) {
      seen = seq;

      // Bounded burst per notify attempt.  This avoids an unbounded signal
      // storm on correct implementations while still giving several chances
      // to interrupt the notifier around the internal futex wake.
      for(unsigned n=0; n<12; ++n) {
        if(lane->stop.load(std::memory_order_acquire) ||
           !lane->inside_notify.load(std::memory_order_acquire)) {
          break;
        }

        pthread_kill(lane->notifier_thread, SIGUSR1);

        // Vary the delivery point slightly instead of dumping all signals at
        // exactly the same spot before the notifier reaches atomic::notify_one.
        volatile unsigned junk = 0;
        for(unsigned k=0; k<80 + 25*n; ++k) {
          junk += k;
        }

        if((n & 3u) == 3u) {
          std::this_thread::yield();
        }
      }
    }
    else {
      spin_pause();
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
  const unsigned lanes = hc < 2 ? 2 : (hc > 6 ? 6 : hc);

  std::vector<Lane*> lane;
  std::vector<std::thread> waiters;
  std::vector<std::thread> notifiers;
  std::vector<std::thread> signalers;

  lane.reserve(lanes);
  waiters.reserve(lanes);
  notifiers.reserve(lanes);
  signalers.reserve(lanes);

  for(unsigned i=0; i<lanes; ++i) {
    Lane* l = new Lane;
    lane.push_back(l);

    waiters.emplace_back(waiter_loop, l);
    notifiers.emplace_back(notifier_loop, l);
    signalers.emplace_back(signaler_loop, l);
  }

  std::vector<std::chrono::steady_clock::time_point> suspicious(
    lanes, std::chrono::steady_clock::time_point{}
  );

  const auto global_deadline =
    std::chrono::steady_clock::now() + std::chrono::seconds(23);

  int round = 1;

  while(std::chrono::steady_clock::now() < global_deadline) {
    std::fprintf(stderr, "ROUND %d\n", round++);
    std::fflush(stderr);

    const auto round_deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(80);

    while(std::chrono::steady_clock::now() < round_deadline) {
      const auto now = std::chrono::steady_clock::now();

      for(unsigned i=0; i<lanes; ++i) {
        Lane* l = lane[i];

        const bool lost_wakeup_shape =
          l->phase.load(std::memory_order_acquire) == 1 &&
          l->predicate.load(std::memory_order_acquire) &&
          l->notify_returned.load(std::memory_order_acquire) &&
          l->notifier.num_waiters() != 0;

        if(lost_wakeup_shape) {
          if(suspicious[i] == std::chrono::steady_clock::time_point{}) {
            suspicious[i] = now;
          }
          else if(now - suspicious[i] > std::chrono::milliseconds(250)) {
            fail("lost wakeup: notify_one returned but waiter remained blocked");
          }
        }
        else {
          suspicious[i] = std::chrono::steady_clock::time_point{};
        }
      }

      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  for(Lane* l : lane) {
    l->stop.store(true, std::memory_order_release);
    l->predicate.store(true, std::memory_order_release);
    l->notifier.notify_all();
  }

  for(auto& t : signalers) {
    t.join();
  }

  for(auto& t : notifiers) {
    t.join();
  }

  for(Lane* l : lane) {
    l->predicate.store(true, std::memory_order_release);
    l->notifier.notify_all();
  }

  for(auto& t : waiters) {
    t.join();
  }

  for(Lane* l : lane) {
    if(l->notifier.num_waiters() != 0) {
      fail("waiter count leaked at shutdown");
    }
    delete l;
  }

  return 0;
}

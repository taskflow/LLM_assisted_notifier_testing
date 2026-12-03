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
#include <algorithm>

extern "C" void slow_signal_handler(int) {
  // Deliberately burn a little time in the interrupted worker.  If the signal
  // lands after commit_wait has linked the waiter into the stack but before it
  // executes the park-side state.store(kWaiting), this widens the otherwise
  // tiny lost-wakeup window.
  volatile unsigned x = 0;
  for(unsigned i = 0; i < 80000; ++i) {
    x += i;
  }
  (void)x;
}

int main() {
  using clock = std::chrono::steady_clock;

  struct sigaction sa;
  sa.sa_handler = slow_signal_handler;
  sigemptyset(&sa.sa_mask);
  sa.sa_flags = 0;
  if(sigaction(SIGUSR1, &sa, nullptr) != 0) {
    fail("sigaction(SIGUSR1) failed");
  }

  unsigned hc = std::thread::hardware_concurrency();
  if(hc == 0) {
    hc = 8;
  }

  // The original test mostly synchronized on num_waiters(), which observes a
  // waiter only after _park has stored kWaiting.  That tends to notify after the
  // vulnerable post-CAS/pre-park window has already closed.  This test instead
  // synchronizes on "entered commit_wait" and then uses oversubscription,
  // signal interruption, and cache-line readers to make that internal window
  // much more likely to be hit.
  size_t W = static_cast<size_t>(hc) * 8;
  if(W < 64) {
    W = 64;
  }
  if(W > 256) {
    W = 256;
  }

  constexpr int MAX_ROUNDS = 200000;

  tf::NonblockingNotifier notifier(W);

  std::atomic<int> round {0};
  std::atomic<int> predicate {0};
  std::atomic<size_t> prepared {0};
  std::atomic<size_t> entered_commit {0};
  std::atomic<size_t> done {0};
  std::atomic<bool> gate {false};
  std::atomic<bool> stop {false};

  std::vector<pthread_t> pthreads(W);
  std::atomic<size_t> registered {0};

  std::vector<std::thread> workers;
  workers.reserve(W);

  for(size_t id = 0; id < W; ++id) {
    workers.emplace_back([&, id] {
      pthreads[id] = pthread_self();
      registered.fetch_add(1, std::memory_order_release);

      for(int r = 1; r <= MAX_ROUNDS; ++r) {
        while(!stop.load(std::memory_order_acquire) &&
              round.load(std::memory_order_acquire) < r) {
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        notifier.prepare_wait(id);
        prepared.fetch_add(1, std::memory_order_acq_rel);

        while(!gate.load(std::memory_order_acquire)) {
          if(stop.load(std::memory_order_acquire)) {
            notifier.cancel_wait(id);
            done.fetch_add(1, std::memory_order_acq_rel);
            return;
          }
          std::this_thread::yield();
        }

        if(predicate.load(std::memory_order_seq_cst) == r) {
          notifier.cancel_wait(id);
        }
        else {
          entered_commit.fetch_add(1, std::memory_order_acq_rel);
          notifier.commit_wait(id);
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  while(registered.load(std::memory_order_acquire) < W) {
    std::this_thread::yield();
  }

  std::atomic<bool> armed {false};
  std::atomic<bool> helpers_stop {false};

  const size_t signaler_count = std::min<size_t>(8, std::max<size_t>(2, hc / 2));
  std::vector<std::thread> signalers;
  signalers.reserve(signaler_count);

  for(size_t s = 0; s < signaler_count; ++s) {
    signalers.emplace_back([&, s] {
      size_t start = (s * W) / signaler_count;
      size_t end   = ((s + 1) * W) / signaler_count;
      if(end <= start) {
        start = 0;
        end = W;
      }

      while(!helpers_stop.load(std::memory_order_acquire)) {
        if(!armed.load(std::memory_order_acquire)) {
          std::this_thread::yield();
          continue;
        }

        for(size_t i = start; i < end; ++i) {
          pthread_kill(pthreads[i], SIGUSR1);
        }
      }
    });
  }

  const size_t observer_count = std::min<size_t>(4, std::max<size_t>(1, hc / 2));
  std::vector<std::thread> observers;
  observers.reserve(observer_count);

  for(size_t i = 0; i < observer_count; ++i) {
    observers.emplace_back([&] {
      while(!helpers_stop.load(std::memory_order_acquire)) {
        if(armed.load(std::memory_order_acquire)) {
          // Public API only.  The value is intentionally ignored; repeatedly
          // reading waiter states increases cache traffic on the state that the
          // waiter is about to store before parking.
          (void)notifier.num_waiters();
        }
        else {
          std::this_thread::yield();
        }
      }
    });
  }

  auto send_signal_burst = [&] {
    for(size_t pass = 0; pass < 2; ++pass) {
      for(size_t i = 0; i < W; ++i) {
        pthread_kill(pthreads[i], SIGUSR1);
      }
    }
  };

  const auto start = clock::now();
  const auto stop_starting_rounds = start + std::chrono::seconds(18);
  int completed_rounds = 0;

  for(int r = 1; r <= MAX_ROUNDS; ++r) {
    if(clock::now() >= stop_starting_rounds) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_seq_cst);
    entered_commit.store(0, std::memory_order_seq_cst);
    done.store(0, std::memory_order_seq_cst);
    gate.store(false, std::memory_order_seq_cst);

    round.store(r, std::memory_order_release);

    const auto prepared_deadline = clock::now() + std::chrono::seconds(2);
    while(prepared.load(std::memory_order_acquire) < W) {
      if(clock::now() > prepared_deadline) {
        fail("workers did not all reach prepare_wait");
      }
      std::this_thread::yield();
    }

    armed.store(true, std::memory_order_release);
    gate.store(true, std::memory_order_release);

    size_t target;
    switch(r & 7) {
      case 0: target = 1; break;
      case 1: target = 2; break;
      case 2: target = std::max<size_t>(1, W / 16); break;
      case 3: target = std::max<size_t>(1, W / 8); break;
      case 4: target = std::max<size_t>(1, W / 4); break;
      case 5: target = std::max<size_t>(1, W / 2); break;
      case 6: target = std::max<size_t>(1, (3 * W) / 4); break;
      default: target = W; break;
    }

    const auto enter_deadline =
      clock::now() + std::chrono::microseconds(200 + (r % 5) * 50);

    while(entered_commit.load(std::memory_order_acquire) < target &&
          clock::now() < enter_deadline) {
      std::this_thread::yield();
    }

    // Make interruption likely while commit_wait calls are flowing.
    send_signal_burst();

    // Correct event-count protocol: publish the predicate first, then notify.
    predicate.store(r, std::memory_order_seq_cst);

    const auto notify_until =
      clock::now() + std::chrono::microseconds(1200 + (r % 3) * 300);

    size_t notify_iters = 0;
    do {
      notifier.notify_all();

      if((++notify_iters & 7) == 0) {
        send_signal_burst();
      }

      if(done.load(std::memory_order_acquire) >= W) {
        break;
      }
    } while(clock::now() < notify_until);

    armed.store(false, std::memory_order_release);

    const auto done_deadline = clock::now() + std::chrono::seconds(3);

    while(done.load(std::memory_order_acquire) < W) {
      if(clock::now() > done_deadline) {
        std::fprintf(
          stderr,
          "round=%d done=%zu/%zu entered_commit=%zu num_waiters=%zu\n",
          r,
          done.load(std::memory_order_acquire),
          W,
          entered_commit.load(std::memory_order_acquire),
          notifier.num_waiters()
        );
        fail("not all waiters returned after predicate=true and notify_all");
      }
      std::this_thread::yield();
    }

    completed_rounds = r;
  }

  armed.store(false, std::memory_order_release);
  helpers_stop.store(true, std::memory_order_release);

  for(auto& t : signalers) {
    t.join();
  }
  for(auto& t : observers) {
    t.join();
  }

  stop.store(true, std::memory_order_release);
  gate.store(true, std::memory_order_release);
  round.store(MAX_ROUNDS + 1, std::memory_order_release);

  for(auto& t : workers) {
    t.join();
  }

  std::fprintf(stderr, "completed %d rounds with %zu waiters\n", completed_rounds, W);
  return 0;
}

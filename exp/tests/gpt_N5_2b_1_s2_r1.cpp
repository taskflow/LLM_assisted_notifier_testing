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

  const unsigned hc = std::thread::hardware_concurrency();

  size_t N = hc ? static_cast<size_t>(hc) * 4u : 128u;
  if(N < 64u) {
    N = 64u;
  }
  if(N > 256u) {
    N = 256u;
  }

  const int MAX_ROUNDS = 100000;
  const auto global_deadline = clock::now() + std::chrono::seconds(23);

  tf::NonblockingNotifier notifier(N);

  std::atomic<int> current_round {-1};
  std::atomic<int> release_round {-1};
  std::atomic<bool> stop {false};
  std::atomic<bool> predicate {false};

  std::atomic<int> prepared {0};   // workers that have called prepare_wait
  std::atomic<int> entering {0};   // workers that saw predicate false and are entering commit_wait
  std::atomic<int> done {0};       // workers that completed the round

  std::vector<std::thread> threads;
  threads.reserve(N);

  for(size_t i=0; i<N; ++i) {
    threads.emplace_back([&, i] {
      for(int r=0; r<MAX_ROUNDS; ++r) {
        while(current_round.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            return;
          }
          std::this_thread::yield();
        }

        if(stop.load(std::memory_order_acquire)) {
          return;
        }

        // Enter the pre-wait phase.  The main thread deliberately does NOT wait
        // for num_waiters() here, because that would wait until the vulnerable
        // commit-to-park window has already closed.
        notifier.prepare_wait(i);
        prepared.fetch_add(1, std::memory_order_acq_rel);

        while(release_round.load(std::memory_order_acquire) < r) {
          if(stop.load(std::memory_order_acquire)) {
            // In normal execution stop is only set between rounds, so this path
            // should not be needed.  If it happens, complete the protocol.
            notifier.cancel_wait(i);
            return;
          }
          std::this_thread::yield();
        }

        // This is the required second predicate check.  Seeing the predicate
        // become true here is correct behavior, not a test failure.
        if(predicate.load(std::memory_order_seq_cst)) {
          notifier.cancel_wait(i);
          done.fetch_add(1, std::memory_order_acq_rel);
          continue;
        }

        // Tell the main thread that this worker has passed the predicate
        // re-check and is about to enter commit_wait.  Notifications are varied
        // around this point to try to hit the race where a waiter is linked into
        // the stack but has not yet stored kWaiting in _park.
        entering.fetch_add(1, std::memory_order_acq_rel);

        notifier.commit_wait(i);

        if(!predicate.load(std::memory_order_seq_cst)) {
          fail("waiter returned from commit_wait before predicate became true");
        }

        done.fetch_add(1, std::memory_order_acq_rel);
      }
    });
  }

  int rounds_run = 0;

  for(int r=0; r<MAX_ROUNDS; ++r) {
    if(clock::now() + std::chrono::seconds(6) >= global_deadline) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    prepared.store(0, std::memory_order_seq_cst);
    entering.store(0, std::memory_order_seq_cst);
    done.store(0, std::memory_order_seq_cst);
    predicate.store(false, std::memory_order_seq_cst);
    release_round.store(r - 1, std::memory_order_release);

    current_round.store(r, std::memory_order_release);

    {
      const auto deadline = clock::now() + std::chrono::seconds(3);
      while(prepared.load(std::memory_order_acquire) != static_cast<int>(N)) {
        if(clock::now() >= deadline) {
          std::fprintf(
            stderr,
            "prepared=%d expected=%zu entering=%d done=%d waiters=%zu\n",
            prepared.load(std::memory_order_acquire),
            N,
            entering.load(std::memory_order_acquire),
            done.load(std::memory_order_acquire),
            notifier.num_waiters()
          );
          fail("timeout waiting for all workers to enter pre-wait state");
        }
        std::this_thread::yield();
      }
    }

    // Release all workers from the artificial pre-wait barrier.  They will
    // re-check the predicate, observe false, and move toward commit_wait.
    release_round.store(r, std::memory_order_release);

    // Vary when the notification is sent.  Some rounds notify as soon as one
    // worker is about to commit; others wait for more workers to be in or near
    // commit_wait.  This avoids the original test's mistake of synchronizing
    // until every waiter is fully parked.
    size_t target = 1;
    switch(r & 15) {
      case 0:  target = 1; break;
      case 1:  target = 2; break;
      case 2:  target = (N / 32u) + 1u; break;
      case 3:  target = (N / 16u) + 1u; break;
      case 4:  target = (N / 8u) + 1u; break;
      case 5:  target = (N / 4u) + 1u; break;
      case 6:  target = (N / 2u) + 1u; break;
      case 7:  target = N > 1u ? N - 1u : 1u; break;
      case 8:  target = N; break;
      case 9:  target = 1; break;
      case 10: target = 2; break;
      case 11: target = (N / 8u) + 1u; break;
      case 12: target = (N / 4u) + 1u; break;
      case 13: target = (N / 2u) + 1u; break;
      case 14: target = N > 3u ? N - 3u : 1u; break;
      case 15: target = 1; break;
    }
    if(target > N) {
      target = N;
    }

    {
      const auto deadline = clock::now() + std::chrono::seconds(3);
      while(entering.load(std::memory_order_acquire) < static_cast<int>(target)) {
        if(clock::now() >= deadline) {
          std::fprintf(
            stderr,
            "prepared=%d entering=%d target=%zu done=%d waiters=%zu\n",
            prepared.load(std::memory_order_acquire),
            entering.load(std::memory_order_acquire),
            target,
            done.load(std::memory_order_acquire),
            notifier.num_waiters()
          );
          fail("timeout waiting for workers to approach commit_wait");
        }
        std::this_thread::yield();
      }
    }

    // Add small deterministic timing variation.  The purpose is to sample many
    // relative positions around the commit_wait CAS and the subsequent park.
    unsigned spins = 0;
    switch((r >> 4) & 15) {
      case 0:  spins = 0; break;
      case 1:  spins = 1; break;
      case 2:  spins = 2; break;
      case 3:  spins = 4; break;
      case 4:  spins = 8; break;
      case 5:  spins = 16; break;
      case 6:  spins = 32; break;
      case 7:  spins = 64; break;
      case 8:  spins = 128; break;
      case 9:  spins = 256; break;
      case 10: spins = 512; break;
      case 11: spins = 1024; break;
      case 12: spins = 0; std::this_thread::yield(); break;
      case 13: spins = 16; std::this_thread::yield(); break;
      case 14: spins = 64; std::this_thread::yield(); break;
      case 15: spins = 256; std::this_thread::yield(); break;
    }

    for(unsigned s=0; s<spins; ++s) {
      std::atomic_signal_fence(std::memory_order_seq_cst);
    }

    predicate.store(true, std::memory_order_seq_cst);
    notifier.notify_all();

    {
      const auto deadline = clock::now() + std::chrono::seconds(3);
      while(done.load(std::memory_order_acquire) != static_cast<int>(N)) {
        if(clock::now() >= deadline) {
          std::fprintf(
            stderr,
            "done=%d expected=%zu prepared=%d entering=%d waiters=%zu\n",
            done.load(std::memory_order_acquire),
            N,
            prepared.load(std::memory_order_acquire),
            entering.load(std::memory_order_acquire),
            notifier.num_waiters()
          );
          fail("timeout waiting for notify_all to release all workers");
        }
        std::this_thread::yield();
      }
    }

    if(notifier.num_waiters() != 0) {
      std::fprintf(stderr, "waiters=%zu after done reached N\n", notifier.num_waiters());
      fail("notifier still reports committed waiters after round completed");
    }

    ++rounds_run;
  }

  if(rounds_run == 0) {
    fail("test did not run any rounds");
  }

  stop.store(true, std::memory_order_release);
  predicate.store(true, std::memory_order_seq_cst);
  current_round.store(MAX_ROUNDS, std::memory_order_release);
  release_round.store(MAX_ROUNDS, std::memory_order_release);
  notifier.notify_all();

  for(auto& t : threads) {
    t.join();
  }

  if(notifier.num_waiters() != 0) {
    fail("notifier has waiters at end of test");
  }

  return 0;
}

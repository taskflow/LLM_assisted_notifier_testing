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

struct alignas(64) Slot {
  tf::NonblockingNotifier notifier;
  std::atomic<int> predicate;
  std::atomic<int> entered;
  std::atomic<int> notifying;
  std::atomic<int> sent;
  std::atomic<int> done;

  Slot() :
    notifier(1),
    predicate(0),
    entered(0),
    notifying(0),
    sent(0),
    done(0) {
  }
};

inline unsigned mix(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352dU;
  x ^= x >> 15;
  x *= 0x846ca68bU;
  x ^= x >> 16;
  return x;
}

inline void tiny_pause(unsigned n) {
  for(unsigned i=0; i<n; ++i) {
    std::atomic_signal_fence(std::memory_order_seq_cst);
  }
}

bool wait_for_round(const std::atomic<int>& round, const std::atomic<bool>& stop, int r) {
  for(;;) {
    if(stop.load(std::memory_order_acquire)) {
      return false;
    }
    int g = round.load(std::memory_order_acquire);
    if(g == r) {
      return true;
    }
    if(g > r) {
      return false;
    }
    std::this_thread::yield();
  }
}

void waiter_thread(
  Slot* s,
  int id,
  int rounds,
  const std::atomic<int>* round,
  const std::atomic<bool>* stop
) {
  for(int r=1; r<=rounds; ++r) {
    if(!wait_for_round(*round, *stop, r)) {
      return;
    }

    while(s->predicate.load(std::memory_order_relaxed) < r) {
      // The notifier waits for this marker, so it races specifically with the
      // prepare/recheck/commit protocol rather than running before the waiter
      // has observed the predicate as false.
      s->entered.store(r, std::memory_order_release);

      unsigned h = mix(static_cast<unsigned>(r * 1315423911u + id * 2654435761u));

      // Sometimes let the notifier run before prepare_wait; a correct
      // implementation must still be safe because the second predicate check
      // should observe the predicate.
      tiny_pause(h & 31u);
      if((h & 512u) != 0u) {
        std::this_thread::yield();
      }

      s->notifier.prepare_wait(0);

      // Widen the pre-wait window so notify_one often observes a prewaiter.
      tiny_pause((h >> 5) & 63u);
      if((h & 1024u) != 0u) {
        std::this_thread::yield();
      }

      if(s->predicate.load(std::memory_order_relaxed) < r) {
        s->notifier.commit_wait(0);

        // No correct implementation should let commit_wait return before the
        // notifying thread for this round has even started changing the
        // predicate and calling notify_one.
        if(s->notifying.load(std::memory_order_acquire) < r &&
           s->predicate.load(std::memory_order_relaxed) < r) {
          fail("commit_wait returned before any notification for the round began");
        }
      }
      else {
        s->notifier.cancel_wait(0);
      }
    }

    s->done.store(r, std::memory_order_release);
  }
}

void notifier_thread(
  Slot* s,
  int id,
  int rounds,
  const std::atomic<int>* round,
  const std::atomic<bool>* stop
) {
  for(int r=1; r<=rounds; ++r) {
    if(!wait_for_round(*round, *stop, r)) {
      return;
    }

    while(s->entered.load(std::memory_order_acquire) < r) {
      if(stop->load(std::memory_order_acquire)) {
        return;
      }
      if(round->load(std::memory_order_acquire) != r) {
        return;
      }
      std::this_thread::yield();
    }

    unsigned h = mix(static_cast<unsigned>(r * 2246822519u + id * 3266489917u));

    // Sweep the relative timing of predicate store / notify_one against the
    // waiter's prepare and second predicate check.
    tiny_pause(h & 127u);
    if((h & 256u) != 0u) {
      std::this_thread::yield();
    }

    s->notifying.store(r, std::memory_order_release);
    s->predicate.store(r, std::memory_order_relaxed);
    s->notifier.notify_one();
    s->sent.store(r, std::memory_order_release);
  }
}

}  // namespace

int main() {
  unsigned hc = std::thread::hardware_concurrency();

  int pairs = hc == 0 ? 4 : static_cast<int>(hc);
  if(pairs < 4) {
    pairs = 4;
  }
  if(pairs > 16) {
    pairs = 16;
  }

  // With 4..16 independent pairs and 5000 rounds, this performs 20k..80k
  // precisely targeted race attempts while remaining comfortably below the
  // time limit on normal machines.
  constexpr int ROUNDS = 5000;

  std::vector<Slot*> slots;
  slots.reserve(static_cast<size_t>(pairs));
  for(int i=0; i<pairs; ++i) {
    slots.push_back(new Slot());
  }

  std::atomic<int> round{0};
  std::atomic<bool> stop{false};
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(pairs * 2));

  for(int i=0; i<pairs; ++i) {
    threads.emplace_back(waiter_thread, slots[static_cast<size_t>(i)], i, ROUNDS, &round, &stop);
    threads.emplace_back(notifier_thread, slots[static_cast<size_t>(i)], i, ROUNDS, &round, &stop);
  }

  const auto test_start = std::chrono::steady_clock::now();
  const auto latest_round_start = test_start + std::chrono::seconds(19);

  int completed_rounds = 0;

  for(int r=1; r<=ROUNDS; ++r) {
    if(std::chrono::steady_clock::now() > latest_round_start) {
      break;
    }

    std::fprintf(stderr, "ROUND %d\n", r);
    std::fflush(stderr);

    round.store(r, std::memory_order_release);
    const auto start = std::chrono::steady_clock::now();

    for(;;) {
      bool all_done = true;
      bool all_sent = true;

      for(int i=0; i<pairs; ++i) {
        Slot* s = slots[static_cast<size_t>(i)];
        if(s->done.load(std::memory_order_acquire) < r) {
          all_done = false;
        }
        if(s->sent.load(std::memory_order_acquire) < r) {
          all_sent = false;
        }
      }

      if(all_done && all_sent) {
        completed_rounds = r;
        break;
      }

      auto now = std::chrono::steady_clock::now();

      if(all_sent && now - start > std::chrono::milliseconds(1500)) {
        fail("waiter did not finish after predicate was set and notify_one returned");
      }

      if(now - start > std::chrono::seconds(5)) {
        fail("round made no progress within timeout");
      }

      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
  }

  stop.store(true, std::memory_order_release);
  round.store(ROUNDS + 1, std::memory_order_release);

  for(auto& t : threads) {
    t.join();
  }

  for(int i=0; i<pairs; ++i) {
    delete slots[static_cast<size_t>(i)];
  }

  std::fprintf(stderr, "completed %d rounds with %d notifier/waiter pairs\n",
               completed_rounds, pairs);
  return 0;
}

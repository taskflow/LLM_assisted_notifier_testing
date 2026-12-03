// Memory-model litmus tests, used to check the experiment's architecture
// control: we want to claim that building -arch x86_64 and running under
// Rosetta gives TSO behaviour on this laptop, so it can stand in for x86.
//
// Two tests, because they say different things:
//
//   SB (store buffer / Dekker)   T1: x=1; r1=y      T2: y=1; r2=x
//     r1==0 && r2==0 requires StoreLoad reordering. ALLOWED ON BOTH x86 and
//     ARM - x86 TSO does not give StoreLoad ordering for free, that is what
//     MFENCE is for. So SB is useless as an architecture discriminator, and
//     that is exactly why it matters here: the notifier's prepare_wait /
//     notify pair is an SB pattern, so bugs A1, A5 and N1 break the algorithm
//     on x86 too, not just on ARM.
//
//   MP (message passing)         T1: data=1; flag=1  T2: r_flag=flag; r_data=data
//     r_flag==1 && r_data==0 requires either store-store or load-load
//     reordering. FORBIDDEN on x86 TSO, ALLOWED on ARM. This is the test that
//     actually tells the two apart.
//
// Each round needs TWO barriers: one to release both threads together, one to
// confirm both finished before results are read. With only the first, thread 1
// reads thread 2's result before it is written and picks up a stale value,
// which reports ~50% on every architecture.
//
// usage: litmus [iterations]

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>

struct Barrier {
  std::atomic<int> count{0};
  std::atomic<int> generation{0};

  void wait() {
    const int gen = generation.load(std::memory_order_acquire);
    if (count.fetch_add(1, std::memory_order_acq_rel) == 1) {  // two threads
      count.store(0, std::memory_order_relaxed);
      generation.fetch_add(1, std::memory_order_release);
    } else {
      while (generation.load(std::memory_order_acquire) == gen) {
        // spin so both threads stay hot and land in the window together
      }
    }
  }
};

static long run_sb(long iters) {
  std::atomic<int> x(0), y(0);
  Barrier start, done;
  int r1 = 0, r2 = 0;
  long violations = 0;

  std::thread t2([&]() {
    for (long i = 0; i < iters; ++i) {
      start.wait();
      y.store(1, std::memory_order_relaxed);
      r2 = x.load(std::memory_order_relaxed);
      done.wait();
    }
  });

  for (long i = 0; i < iters; ++i) {
    x.store(0, std::memory_order_relaxed);
    y.store(0, std::memory_order_relaxed);
    start.wait();
    x.store(1, std::memory_order_relaxed);
    r1 = y.load(std::memory_order_relaxed);
    done.wait();
    if (r1 == 0 && r2 == 0) ++violations;
  }

  t2.join();
  return violations;
}

static long run_mp(long iters) {
  std::atomic<int> data(0), flag(0);
  Barrier start, done;
  int r_flag = 0, r_data = 0;
  long violations = 0;

  std::thread t2([&]() {
    for (long i = 0; i < iters; ++i) {
      start.wait();
      r_flag = flag.load(std::memory_order_relaxed);
      r_data = data.load(std::memory_order_relaxed);
      done.wait();
    }
  });

  for (long i = 0; i < iters; ++i) {
    data.store(0, std::memory_order_relaxed);
    flag.store(0, std::memory_order_relaxed);
    start.wait();
    data.store(1, std::memory_order_relaxed);
    flag.store(1, std::memory_order_relaxed);
    done.wait();
    // saw the flag but not the data it was supposed to publish
    if (r_flag == 1 && r_data == 0) ++violations;
  }

  t2.join();
  return violations;
}

// Barrier-per-round MP comes back 0 even on arm64: the barrier's acquire /
// release RMWs order exactly the accesses we are trying to catch reordering.
// The usual fix is to drop the per-round sync entirely and let both threads
// free-run over arrays, one fresh slot per iteration, counting afterwards.
static long run_mp_free(long iters) {
  std::atomic<int>* data = new std::atomic<int>[iters];
  std::atomic<int>* flag = new std::atomic<int>[iters];
  int* r_flag = new int[iters];
  int* r_data = new int[iters];

  for (long i = 0; i < iters; ++i) {
    data[i].store(0, std::memory_order_relaxed);
    flag[i].store(0, std::memory_order_relaxed);
    r_flag[i] = 0;
    r_data[i] = 0;
  }

  Barrier go;
  std::thread t2([&]() {
    go.wait();
    for (long i = 0; i < iters; ++i) {
      r_flag[i] = flag[i].load(std::memory_order_relaxed);
      r_data[i] = data[i].load(std::memory_order_relaxed);
    }
  });

  go.wait();
  for (long i = 0; i < iters; ++i) {
    data[i].store(1, std::memory_order_relaxed);
    flag[i].store(1, std::memory_order_relaxed);
  }
  t2.join();

  long violations = 0;
  for (long i = 0; i < iters; ++i) {
    if (r_flag[i] == 1 && r_data[i] == 0) ++violations;
  }

  delete[] data;
  delete[] flag;
  delete[] r_flag;
  delete[] r_data;
  return violations;
}

int main(int argc, char** argv) {
  const long iters = (argc > 1) ? std::atol(argv[1]) : 1000000;

#if defined(__aarch64__)
  const char* arch = "arm64";
#elif defined(__x86_64__)
  const char* arch = "x86_64";
#else
  const char* arch = "unknown";
#endif

  const long sb = run_sb(iters);
  const long mp = run_mp(iters);
  const long mpf = run_mp_free(iters);

  std::printf("%-7s iters=%ld  SB=%ld (%.4f%%, allowed on both)  "
              "MP_barrier=%ld  MP_free=%ld (%.4f%%, forbidden on x86)\n",
              arch, iters, sb, 100.0 * sb / iters, mp,
              mpf, 100.0 * mpf / iters);
  return 0;
}

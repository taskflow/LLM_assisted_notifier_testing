// Minimal compile + link check for a variant include tree.
// Exercises every mutated entry point so a broken patch fails here, not later.
#include <taskflow/core/error.hpp>
#include <taskflow/core/atomic_notifier.hpp>
#include <taskflow/core/nonblocking_notifier.hpp>
#include <cstdio>

int main() {
  {
    tf::AtomicNotifier a(4);
    a.prepare_wait(0);
    a.cancel_wait(0);
    a.notify_one();
    a.notify_all();
    a.notify_n(2);
    std::printf("atomic size=%zu waiters=%zu\n", a.size(), a.num_waiters());
  }
  {
    tf::NonblockingNotifier n(4);
    n.prepare_wait(0);
    n.cancel_wait(0);
    n.notify_one();
    n.notify_all();
    n.notify_n(2);
    std::printf("nonblocking size=%zu waiters=%zu\n", n.size(), n.num_waiters());
  }
  return 0;
}

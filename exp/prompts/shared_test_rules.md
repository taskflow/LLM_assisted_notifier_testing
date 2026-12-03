## Rules for the test you write

Write exactly one C++ file. Put it in a single fenced ```cpp block and put
nothing else in a code fence, so it can be extracted automatically.

Start from this preamble unchanged, then write your test below it:

```cpp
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
```

Requirements:

- The file must compile with `c++ -std=c++20 -O2 -pthread` and no edits.
- Print `ROUND <n>` to stderr at the start of each round, so the round at which
  a failure first appears can be recorded.
- Do not run longer than 25 seconds in the worst case. Bound your own loops;
  the harness kills anything past 30 seconds and records that as a hang.
- Call `fail()` when the test observes incorrect behaviour. Return 0 otherwise.
- Do not use `assert()` for your own checks; use `fail()` so the reason is
  recorded. (Assertions inside the notifier itself are left enabled.)
- The test must be correct against a correct implementation: it will also be
  run against the unmodified notifier, and failing there counts against you.

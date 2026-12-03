// TSan instrument check. On a working TSan this prints a data-race warning.
// On this machine (macOS 15 / Apple clang 17 / arm64) it HANGS instead and
// then survives SIGKILL, which is why the TSan baseline is not usable here.
// See BUG_SPEC.md.
// deliberate data race: two threads write a plain int with no synchronization
#include <thread>
#include <cstdio>
int shared = 0;
int main() {
  std::thread a([]{ for (int i = 0; i < 100000; ++i) shared++; });
  std::thread b([]{ for (int i = 0; i < 100000; ++i) shared++; });
  a.join(); b.join();
  std::printf("%d\n", shared);
  return 0;
}

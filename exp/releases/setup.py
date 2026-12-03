#!/usr/bin/env python3
# Builds include trees for released Taskflow notifiers so the phase-2b tests,
# which use today's API (prepare_wait(size_t), num_waiters(), ...), compile
# unchanged against old code.
#
# Each variant = that tag's taskflow/ tree, with the notifier headers replaced
# by a shim that includes the ORIGINAL header untouched and wraps one class.
# The notifier algorithm itself is never edited.
import os, shutil, subprocess, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
TF = os.path.join(ROOT, "taskflow")
OUT = os.path.join(ROOT, "exp", "variants")

# name, tag, class to wrap, kind (atomic: waiter count in _state; eigen: count kWaiting waiters)
TARGETS = [
    ("REL_v360_Notifier",   "v3.6.0",  "Notifier",              "eigen_mutex"),
    ("REL_v370_Notifier",   "v3.7.0",  "Notifier",              "eigen"),
    ("REL_v390_NBV2",       "v3.9.0",  "NonblockingNotifierV2", "eigen"),
    ("REL_v3110_NBV2",      "v3.11.0", "NonblockingNotifierV2", "eigen"),
    ("REL_v400_NB",         "v4.0.0",  None,                    "native"),
    ("REL_v390_AtomicV2",   "v3.9.0",  "AtomicNotifierV2",      "atomic"),
    ("REL_v3110_Atomic",    "v3.11.0", "TFREL_AtomicNotifier",  "atomic"),
]

SHIM = r'''// SHIM (experiment only): wraps the release's own notifier, unmodified.
#pragma once
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <condition_variable>
#include <new>
#include <thread>
#include <vector>
#include <algorithm>
#include <string>
#include <sstream>
#include <memory>
#include <functional>
#include <array>
#include "../utility/os.hpp"
#include "../utility/macros.hpp"
// only to reach _waiters/_state; no behaviour change
#define private public
#define AtomicNotifier TFREL_AtomicNotifier
#define NonblockingNotifier TFREL_NonblockingNotifier
{includes}
#undef AtomicNotifier
#undef NonblockingNotifier
#undef private
namespace tf {{
class TfRelCompat {{
 public:
  using Old = {cls};
  explicit TfRelCompat(size_t N) : _n(N) {{}}
  void prepare_wait(size_t i) {{ _n.prepare_wait(&_n._waiters[i]); }}
  void commit_wait(size_t i)  {{ _n.commit_wait(&_n._waiters[i]); }}
  void cancel_wait(size_t i)  {{ _n.cancel_wait(&_n._waiters[i]); }}
  void notify_one() {{ {one} }}
  void notify_all() {{ {all} }}
  void notify_n(size_t n) {{ _n.notify_n(n); }}
  size_t size() const {{ return _n._waiters.size(); }}
  size_t num_waiters() {{ {numw} }}
  Old _n;
}};
using AtomicNotifier = TfRelCompat;
using NonblockingNotifier = TfRelCompat;
}}
'''

def sh(*a, **k): return subprocess.run(a, check=True, **k)

for name, tag, cls, kind in TARGETS:
    dst = os.path.join(OUT, name)
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst)
    tar = subprocess.run(["git", "-C", TF, "archive", tag, "taskflow"], check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", dst], input=tar, check=True)
    core = os.path.join(dst, "taskflow", "core")
    # error.hpp is included first by every test; keep the release's own
    if kind == "native":
        continue
    incs = []
    for h in ["notifier.hpp", "atomic_notifier.hpp", "nonblocking_notifier.hpp"]:
        p = os.path.join(core, h)
        if os.path.exists(p):
            os.rename(p, os.path.join(core, "orig_" + h))
            incs.append('#include "orig_%s"' % h)
    if cls == "Notifier":
        one, allc = "_n.notify(false);", "_n.notify(true);"
    else:
        one, allc = "_n.notify_one();", "_n.notify_all();"
    if kind == "atomic":
        numw = "return _n._state.load() & Old::WAITER_MASK;"
    elif kind == "eigen_mutex":
        numw = ("size_t k = 0; for (auto& w : _n._waiters) { std::scoped_lock l(w.mu); "
                "k += (w.state == Old::Waiter::kWaiting); } return k;")
    else:
        numw = ("size_t k = 0; for (auto& w : _n._waiters) "
                "k += (w.state.load(std::memory_order_relaxed) == Old::Waiter::kWaiting); return k;")
    shim = SHIM.format(includes="\n".join(incs), cls=cls, one=one, all=allc, numw=numw)
    for h in ["atomic_notifier.hpp", "nonblocking_notifier.hpp"]:
        open(os.path.join(core, h), "w").write(shim.replace("#pragma once", "#pragma once") if h == "atomic_notifier.hpp"
                                               else '#include "atomic_notifier.hpp"\n')
    print(name, tag, cls, "->", incs)

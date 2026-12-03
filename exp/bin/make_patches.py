#!/usr/bin/env python3
# Makes the bug patches in exp/bugs/ from the pristine headers.
# Each mutation says which lines it expects to see, so if taskflow ever gets
# updated this errors out instead of writing a patch that does nothing.
# (That is what went wrong with the original A5 and N3 - see BUG_SPEC.md.)

import difflib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "taskflow", "taskflow")
OUT = os.path.join(ROOT, "exp", "bugs")

AN = "core/atomic_notifier.hpp"
NN = "core/nonblocking_notifier.hpp"

# bug id -> (file, description, [(first line, last line, old lines, new lines)])
# line numbers are 1-based and inclusive, old lines are compared stripped
BUGS = {
    "A1": (AN, "relaxed fence in prepare_wait", [
        (158, 158,
         ["std::atomic_thread_fence(std::memory_order_seq_cst);"],
         ["  std::atomic_thread_fence(std::memory_order_relaxed);"]),
    ]),
    "A2": (AN, "notify_one signals before the epoch CAS", [
        (127, 129,
         ["if(_state.compare_exchange_weak(state, state + EPOCH_INC, std::memory_order_relaxed)) {",
          "_state.notify_one();",
          "break;"],
         ["    _state.notify_one();",
          "    if(_state.compare_exchange_weak(state, state + EPOCH_INC, std::memory_order_relaxed)) {",
          "      break;"]),
    ]),
    "A3": (AN, "notify_one drops the waiter check (control, not a real bug)", [
        (126, 126,
         ["for(uint64_t state = _state.load(std::memory_order_relaxed); state & WAITER_MASK;) {"],
         ["  for(uint64_t state = _state.load(std::memory_order_relaxed);;) {"]),
    ]),
    "A4": (AN, "commit_wait never decrements the waiter count", [
        (171, 171,
         ["_state.fetch_sub(WAITER_INC, std::memory_order_relaxed);"],
         []),
    ]),
    "A5": (AN, "relaxed fence in notify_one (replaces the original A5)", [
        (125, 125,
         ["std::atomic_thread_fence(std::memory_order_seq_cst);"],
         ["  std::atomic_thread_fence(std::memory_order_relaxed);"]),
    ]),
    "N1": (NN, "relaxed fence in prepare_wait", [
        (214, 214,
         ["std::atomic_thread_fence(std::memory_order_seq_cst);"],
         ["    std::atomic_thread_fence(std::memory_order_relaxed);"]),
    ]),
    "N2": (NN, "cancel_wait stops bumping the epoch", [
        (375, 375,
         ["if (_state.compare_exchange_weak(state, state - PREWAITER_INC + EPOCH_INC,"],
         ["      if (_state.compare_exchange_weak(state, state - PREWAITER_INC,"]),
    ]),
    "N3": (NN, "notify_n wakes one waiter then stops (replaces the original N3)", [
        (527, 527,
         ["} while(N > 0);"],
         ["    } while(false);"]),
    ]),
    "N4": (NN, "commit_wait ticket comparison inverted", [
        (307, 307,
         ["if (int64_t((state & EPOCH_MASK) - epoch) < 0) {"],
         ["      if (int64_t((state & EPOCH_MASK) - epoch) > 0) {"]),
    ]),
    "N4b": (NN, "commit_wait returns without parking on its own turn", [
        (315, 315,
         ["if (int64_t((state & EPOCH_MASK) - epoch) > 0) {"],
         ["      if (int64_t((state & EPOCH_MASK) - epoch) >= 0) {"]),
    ]),
    "N5": (NN, "_park drops the compare_exchange guard", [
        (559, 563,
         ["unsigned target = Waiter::kNotSignaled;",
          "if(w->state.compare_exchange_strong(target, Waiter::kWaiting, std::memory_order_relaxed",
          ", std::memory_order_relaxed)) {",
          "w->state.wait(Waiter::kWaiting, std::memory_order_relaxed);",
          "}"],
         ["    w->state.store(Waiter::kWaiting, std::memory_order_relaxed);",
          "    w->state.wait(Waiter::kWaiting, std::memory_order_relaxed);"]),
    ]),
}


def make(bug):
    path, _, hunks = BUGS[bug]
    with open(os.path.join(SRC, path)) as f:
        old = f.readlines()
    new = list(old)

    # go bottom up so the line numbers stay right
    for first, last, expect, replace in sorted(hunks, reverse=True):
        got = [l.strip() for l in new[first - 1:last]]
        want = [l.strip() for l in expect]
        if got != want:
            raise SystemExit("%s: source moved at %s:%d\n  want %s\n  got  %s"
                             % (bug, path, first, want, got))
        new[first - 1:last] = [l + "\n" for l in replace]

    if new == old:
        raise SystemExit("%s: patch would change nothing" % bug)

    name = "taskflow/" + path
    return "".join(difflib.unified_diff(old, new, "a/" + name, "b/" + name))


if not os.path.isdir(OUT):
    os.makedirs(OUT)

for bug in BUGS:
    text = make(bug)
    with open(os.path.join(OUT, bug + ".patch"), "w") as f:
        f.write(text)
    n = len([l for l in text.splitlines()
             if l[0] in "+-" and not l.startswith(("+++", "---"))])
    print("%-4s %-58s %d lines" % (bug, BUGS[bug][1], n))

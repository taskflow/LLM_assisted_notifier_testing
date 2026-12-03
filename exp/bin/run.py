#!/usr/bin/env python3
# Runs a test binary a few times under a timeout and says what happened.
#
# There is no timeout(1) on macOS, and we need more than pass/fail: the
# experiment has to tell a spinning hang (N2, N4) apart from a parked
# deadlock (N5) and from an assertion failure (A4, N4b).
#
# Child output goes to temp FILES, not pipes. With pipes, communicate() blocks
# on EOF, and under Rosetta a test whose threads are parked in __ulock_wait can
# survive SIGKILL and sit in an uninterruptible exiting state (ps shows "UE")
# with its pipe write end never closed. That wedged the harness for 29 minutes
# on the x86_64 A4 run before I caught it. Files have no such dependency.
#
# usage: run.py <reps> <timeout_seconds> <command> [args...]
# prints one CSV line per repetition, exits 1 if the bug showed up at all

import os
import re
import signal
import subprocess
import sys
import tempfile
import time

reps = int(sys.argv[1])
timeout = float(sys.argv[2])
cmd = sys.argv[3:]

# tests are asked to print "ROUND <n>" as they go, so we can report how many
# rounds it took before the first failure (detection latency)
round_re = re.compile(rb"ROUND\s+(\d+)")

wedged = []


def cpu_seconds(pid):
    # NB: getrusage(RUSAGE_CHILDREN) only counts children we have already
    # reaped, so it reads 0 for a process that is still hung - it cannot be
    # used here. ps reports the live cumulative CPU time of the process
    # (summed over its threads), which is what we actually want.
    try:
        out = subprocess.run(["ps", "-p", str(pid), "-o", "time="],
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None
    if not out:
        return None
    total = 0.0
    try:
        for part in out.split(":"):   # [hh,]mm,ss.ss
            total = total * 60 + float(part)
    except ValueError:
        return None
    return total


def kill(pid):
    # the hung variants spin, so an orphan left behind eats a core and quietly
    # contaminates every later measurement. always go through here.
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def last_round(*blobs):
    rounds = []
    for b in blobs:
        rounds += [int(m.group(1)) for m in round_re.finditer(b)]
    return max(rounds) if rounds else ""


def run_once():
    out_f = tempfile.TemporaryFile()
    err_f = tempfile.TemporaryFile()
    start = time.time()
    # start_new_session so we can kill the whole thread group if it hangs
    p = subprocess.Popen(cmd, stdout=out_f, stderr=err_f, start_new_session=True)

    kind = None
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        # a livelock keeps burning CPU, a real deadlock doesn't, so sample
        # the process CPU time over a second and tell them apart that way
        before = cpu_seconds(p.pid)
        time.sleep(1.0)
        after = cpu_seconds(p.pid)
        if before is None or after is None:
            kind = "timeout"
        else:
            kind = "livelock" if after - before > 0.2 else "deadlock"
        kill(p.pid)
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            # survived SIGKILL: uninterruptible. record it and move on rather
            # than blocking the batch. these do not clear until reboot.
            wedged.append(p.pid)
            kind = "unkillable"
    finally:
        if p.poll() is None and kind is None:
            kill(p.pid)

    elapsed = time.time() - start
    out_f.seek(0); err_f.seek(0)
    out, err = out_f.read(), err_f.read()
    out_f.close(); err_f.close()

    if kind is not None:
        return kind, timeout, "", last_round(out, err)

    rc = p.returncode
    if rc == 0:
        kind = "pass"
    elif rc == -signal.SIGABRT:
        kind = "assert"
    elif rc < 0:
        kind = "crash"
    else:
        kind = "fail"
    return kind, elapsed, rc, last_round(out, err)


print("rep,outcome,seconds,exit_code,last_round")
detected = False
for i in range(reps):
    kind, elapsed, rc, rnd = run_once()
    print("%d,%s,%.2f,%s,%s" % (i, kind, elapsed, rc, rnd))
    sys.stdout.flush()
    if kind != "pass":
        detected = True

if wedged:
    sys.stderr.write("WARNING: %d process(es) survived SIGKILL and are wedged: %s\n"
                     % (len(wedged), " ".join(str(p) for p in wedged)))

sys.exit(1 if detected else 0)

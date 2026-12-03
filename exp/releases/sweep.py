#!/usr/bin/env python3
# Screen: every valid phase-2b detector (caught its bug, silent on CLEAN)
# against released notifiers. 1 rep each; any non-pass gets re-verified later.
import os, subprocess, csv, sys, concurrent.futures as cf
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DET = sys.argv[1]
OUT = os.path.join(ROOT, "exp/results/releases_screen.csv")
A = ["REL_v390_AtomicV2", "REL_v3110_Atomic"]
N = ["REL_v360_Notifier", "REL_v370_Notifier", "REL_v390_NBV2", "REL_v3110_NBV2", "REL_v400_NB"]
tests = sorted({l.split()[0]: l.split()[1] for l in open(DET) if l.strip()}.items())
jobs = [(t, v) for t, bug in tests for v in (A if bug.startswith("A") else N)]
os.makedirs(os.path.join(ROOT, "exp/build/rel"), exist_ok=True)
def one(job):
    t, v = job
    b = os.path.join(ROOT, "exp/build/rel", f"{t}__{v}")
    r = subprocess.run([os.path.join(ROOT, "exp/bin/build.sh"), v, os.path.join(ROOT, "exp/tests", t + ".cpp"), b],
                       capture_output=True, text=True)
    if r.returncode:
        return [t, v, "compile_fail", "", "", r.stderr.strip().splitlines()[0][:200] if r.stderr else ""]
    rows = subprocess.run([os.path.join(ROOT, "exp/bin/run.py"), "1", "30", b], capture_output=True, text=True).stdout.strip().splitlines()[1:]
    f = rows[-1].split(",") if rows else ["", "noresult"]
    return [t, v, f[1], f[2] if len(f) > 2 else "", f[4] if len(f) > 4 else "", ""]
with open(OUT, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["test", "release", "outcome", "secs", "round", "note"])
    with cf.ThreadPoolExecutor(3) as ex:
        for i, row in enumerate(ex.map(one, jobs)):
            w.writerow(row); fh.flush()
            if row[2] != "pass": print(i, row, flush=True)
print("done", len(jobs))

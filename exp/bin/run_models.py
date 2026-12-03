#!/usr/bin/env python3
# Walks the manifest and collects model responses.
#
# Resumable by design: a run is "done" if its response file exists and is
# non-empty, so an interrupted batch is restarted by running this again. No
# state file to get out of sync with what is actually on disk.
#
# Model commands come from exp/models.txt; {PROMPT} is the prompt file path.
#
# usage: run_models.py [--phase 2a] [--models claude,gpt] [--limit N] [--dry-run]

import argparse
import csv
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MANIFEST = os.path.join(ROOT, "exp", "results", "manifest.csv")
LOG = os.path.join(ROOT, "exp", "results", "model_calls.csv")


def load_models():
    models = {}
    path = os.path.join(ROOT, "exp", "models.txt")
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            label, _, cmd = line.partition(" ")
            if cmd.strip():
                models[label] = cmd.strip()
    return models


ap = argparse.ArgumentParser()
ap.add_argument("--phase", help="only this phase, e.g. 2a")
ap.add_argument("--models", help="comma-separated subset of model labels")
ap.add_argument("--limit", type=int, help="stop after this many calls")
ap.add_argument("--timeout", type=float, default=600)
ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()

models = load_models()
if not models:
    sys.exit("no models configured in exp/models.txt - add one per line as "
             "'<label> <command with {PROMPT}>'")

wanted = set(a.models.split(",")) if a.models else None

with open(MANIFEST) as f:
    rows = list(csv.DictReader(f))

todo, done = [], 0
for r in rows:
    if a.phase and r["phase"] != a.phase:
        continue
    if r["model"] not in models:
        continue
    if wanted and r["model"] not in wanted:
        continue
    dest = os.path.join(ROOT, r["response"])
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        done += 1
        continue
    todo.append(r)

if a.limit:
    todo = todo[:a.limit]

print("%d already collected, %d to run" % (done, len(todo)))
if a.dry_run:
    for r in todo[:10]:
        print("  %s %s %s sample %s" % (r["model"], r["template"], r["variant"], r["sample"]))
    if len(todo) > 10:
        print("  ... and %d more" % (len(todo) - 10))
    sys.exit(0)

new_log = not os.path.exists(LOG)
logf = open(LOG, "a", newline="")
w = csv.writer(logf)
if new_log:
    w.writerow(["model", "template", "variant", "sample", "seconds",
                "exit_code", "bytes", "response"])

for i, r in enumerate(todo, 1):
    dest = os.path.join(ROOT, r["response"])
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    cmd = models[r["model"]].replace("{PROMPT}", os.path.join(ROOT, r["prompt"]))

    t0 = time.time()
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True,
                           text=True, timeout=a.timeout)
        out, rc = p.stdout, p.returncode
    except subprocess.TimeoutExpired:
        out, rc = "", "timeout"
    secs = time.time() - t0

    if out.strip():
        with open(dest, "w") as f:
            f.write(out)
    else:
        # leave no empty file behind, so the run stays pending and resumable
        sys.stderr.write("EMPTY reply: %s %s %s sample %s (rc=%s)\n"
                         % (r["model"], r["template"], r["variant"], r["sample"], rc))

    w.writerow([r["model"], r["template"], r["variant"], r["sample"],
                round(secs, 2), rc, len(out), r["response"]])
    logf.flush()
    print("[%d/%d] %s %s %s s%s  %.1fs  %d bytes"
          % (i, len(todo), r["model"], r["template"], r["variant"],
             r["sample"], secs, len(out)))

logf.close()

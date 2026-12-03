#!/usr/bin/env python3
# Phase 2c (refinement): feeds every test that missed its bug back to the model
# that wrote it, together with the output of a run, and scores the revision.
#
# A test is refined if it compiled, passed on its variant in every run, and
# passed on unmodified code - i.e. it is not a detector and not a false
# positive. False positives are dropped, not refined: a test that fails on
# correct code has a broken oracle, and none of the 2c templates addresses
# that. The control A3 is skipped, because there is no bug to find.
#
# Only template 2c_1 is used. 2c_2 is for a test that hung, and no missed test
# hung. 2c_3 tells the model the test also passed on x86_64, which was never
# run for generated tests (see BUG_SPEC.md, "Architecture").
#
# One refinement round per test. The revised test is named <original>_r1, so
# first-attempt results in tests.csv and the existing figures are untouched.
#
# usage:
#   refine.py prepare              -> logs, prompts, manifest rows (phase 2c)
#   batch_claude.py submit --phase 2c ; batch_openai.py submit --phase 2c
#   batch_*.py collect
#   refine.py eval [reps] [timeout] -> extracts and scores the revised tests

import csv
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EXP = os.path.join(ROOT, "exp")
TESTS_CSV = os.path.join(EXP, "results", "tests.csv")
MANIFEST = os.path.join(EXP, "results", "manifest.csv")
OUTDIR = os.path.join(EXP, "prompts", "generated", "2c")
TEMPLATE = "2c_1"
TEST_ID = re.compile(r"^(claude|gpt)_(\w+?)_(2b_\d)_s(\d)$")
KEEP = 12                      # lines of test output kept at each end


def notifier_of(variant):
    return "AtomicNotifier" if variant.startswith("A") else "NonblockingNotifier"


def missed_tests():
    out = []
    with open(TESTS_CSV) as f:
        for r in csv.DictReader(f):
            m = TEST_ID.match(r["test"])
            if not m or m.group(2) == "A3" or r["compiled"] != "yes":
                continue
            if r["outcomes"] == "pass" and r["clean_outcomes"] == "pass":
                out.append((r["test"],) + m.groups())
    return out


def capture(job):
    """One run of the original test on its variant; returns the log text."""
    name, _, variant, _, _ = job
    binary = os.path.join(EXP, "build", "t_%s_%s" % (name, variant))
    if not os.path.exists(binary):
        subprocess.run([os.path.join(HERE, "build.sh"), variant,
                        os.path.join(EXP, "tests", name + ".cpp"), binary, "arm64"],
                       check=True, capture_output=True)
    try:
        p = subprocess.run([binary], capture_output=True, timeout=30,
                           start_new_session=True)
        status = "exit code %d" % p.returncode
        text = (p.stdout + p.stderr).decode(errors="replace")
    except subprocess.TimeoutExpired as e:
        status = "killed after 30 s"
        text = ((e.stdout or b"") + (e.stderr or b"")).decode(errors="replace")
    lines = text.splitlines()
    if len(lines) > 2 * KEEP:
        lines = (lines[:KEEP] + ["[... %d lines omitted ...]" % (len(lines) - 2 * KEEP)]
                 + lines[-KEEP:])
    head = ["harness: 5 of 5 earlier runs passed (no failure reported)",
            "harness: this run: %s" % status, "--- test output ---"]
    return job, status, "\n".join(head + lines) + "\n"


def cmd_prepare():
    jobs = missed_tests()
    os.makedirs(OUTDIR, exist_ok=True)
    with open(MANIFEST) as f:
        have = {r["response"] for r in csv.DictReader(f)}
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(capture, jobs))

    rows, skipped = [], 0
    for (name, model, variant, tpl, sample), status, log in results:
        # a test that no longer passes is not a clean "missed" case any more
        if status != "exit code 0":
            print("skip %s: %s on re-run" % (name, status))
            skipped += 1
            continue
        notifier = notifier_of(variant)
        log_path = os.path.join(OUTDIR, name + ".log")
        with open(log_path, "w") as f:
            f.write(log)
        prompt_path = os.path.join(OUTDIR, name + ".txt")
        with open(prompt_path, "w") as f:
            subprocess.run([sys.executable, os.path.join(HERE, "make_prompt.py"),
                            TEMPLATE, variant, notifier,
                            "--test", os.path.join(EXP, "tests", name + ".cpp"),
                            "--output", log_path,
                            "--meta", os.path.join(OUTDIR, name + ".json")],
                           stdout=f, check=True)
        resp = "exp/responses/%s/%s/%s_%s/%s_s%s.md" % (
            model, TEMPLATE, variant, notifier, tpl, sample)
        if resp in have:
            continue
        # "sample" doubles as the source-test id so batch custom_ids stay unique
        rows.append(["2c", TEMPLATE, variant, notifier,
                     os.path.relpath(prompt_path, ROOT), model,
                     "%ss%s" % (tpl, sample), resp, "pending"])
    with open(MANIFEST, "a", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    by = {}
    for r in rows:
        by[r[5]] = by.get(r[5], 0) + 1
    print("missed tests: %d, skipped: %d, manifest rows added: %s"
          % (len(jobs), skipped, by))


def cmd_eval(reps, timeout):
    with open(TESTS_CSV) as f:
        scored = {r["test"] for r in csv.DictReader(f)}
    done = 0
    for name, model, variant, tpl, sample in missed_tests():
        resp = os.path.join(EXP, "responses", model, TEMPLATE,
                            "%s_%s" % (variant, notifier_of(variant)),
                            "%s_s%s.md" % (tpl, sample))
        new = name + "_r1"
        if new in scored or not os.path.exists(resp):
            continue
        src = os.path.join(EXP, "tests", new + ".cpp")
        ok = subprocess.run([os.path.join(HERE, "extract_test.py"), resp, src],
                            capture_output=True).returncode == 0
        if not ok and not (os.path.exists(src) and os.path.getsize(src)):
            with open(TESTS_CSV, "a") as f:
                f.write("%s,%s,arm64,no-code-block,-,-,-,-,-\n" % (new, variant))
            continue
        subprocess.run([os.path.join(HERE, "eval_test.sh"), src, variant,
                        str(reps), str(timeout)], capture_output=True)
        done += 1
        if done % 10 == 0:
            print("  ...%d evaluated" % done, flush=True)
    print("evaluated %d revised tests" % done)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prepare":
        cmd_prepare()
    elif cmd == "eval":
        cmd_eval(int(sys.argv[2]) if len(sys.argv) > 2 else 5,
                 int(sys.argv[3]) if len(sys.argv) > 3 else 30)
    else:
        sys.exit(__doc__ or "usage: refine.py prepare | eval [reps] [timeout]")

#!/usr/bin/env python3
# Rolls exp/results/tests.csv into the Phase 3 metric table.
#
# Definitions follow BUG_SPEC.md:
#   detected        >= 1 non-pass rep against the variant
#   false positive  >= 1 non-pass rep against CLEAN
#   A3 is the control (not a real bug) and is excluded from Bug Detection Rate;
#   it is reported separately as the false-positive probe.
#
# A test that fires on CLEAN is not a detector whatever it does on the variant,
# so it is excluded from detection counts and only counted as a false positive.
#
# The model arm is encoded in the test-name prefix (claude_A1_2b_1_s1 ->
# "claude"), because that is all eval_test.sh records. With more than one arm in
# tests.csv a pooled table is meaningless, so pass --by-model for the
# side-by-side comparison or --model to score one arm alone.
#
# usage: score.py [tests.csv] [--model NAME] [--by-model]

import collections
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
argv = sys.argv[1:]
by_model = "--by-model" in argv
if by_model:
    argv.remove("--by-model")
only_model = None
if "--model" in argv:
    i = argv.index("--model")
    only_model = argv[i + 1]
    del argv[i:i + 2]
path = argv[0] if argv else os.path.join(ROOT, "exp", "results", "tests.csv")


def arm(row):
    """Model arm from the test name: claude_A1_2b_1_s1 -> claude."""
    return row["test"].split("_", 1)[0]

CONTROL = "A3"
REAL_BUGS = ["A1", "A2", "A4", "A5", "N1", "N2", "N3", "N4", "N4b", "N5"]


def frac(row, field):
    # fields look like "3/10"; "-" when the test did not compile
    v = row.get(field, "-")
    if not v or "/" not in v:
        return None
    hit, total = v.split("/")
    return int(hit), int(total)


rows = []
with open(path) as f:
    for r in csv.DictReader(f):
        if r.get("test"):
            rows.append(r)

if not rows:
    sys.exit("no scored tests yet in %s - run eval_test.sh first"
             % os.path.relpath(path, ROOT))

arms = sorted({arm(r) for r in rows})
if only_model:
    rows = [r for r in rows if arm(r) == only_model]
    if not rows:
        sys.exit("no tests for model %r in %s (present: %s)"
                 % (only_model, os.path.relpath(path, ROOT), ", ".join(arms)))


def metrics(rows):
    """The Phase 3 numbers for one set of scored tests."""
    total = len(rows)
    compiled = [r for r in rows if r["compiled"] == "yes"]

    fp = [r for r in compiled if (frac(r, "false_positive") or (0, 0))[0] > 0]
    fp_names = {(r["test"], r["variant"]) for r in fp}

    # only tests that are quiet on correct code can count as detectors
    valid = [r for r in compiled if (r["test"], r["variant"]) not in fp_names]

    detected_by_bug = collections.defaultdict(bool)
    latencies = []
    for r in valid:
        if r["variant"] == CONTROL:
            continue
        d = frac(r, "detected")
        if d and d[0] > 0:
            detected_by_bug[r["variant"]] = True
            if r["first_round"] not in ("-", ""):
                latencies.append(int(r["first_round"]))

    # the control: any detection here is a false alarm on correct behaviour
    control = [r for r in compiled if r["variant"] == CONTROL]
    control_fired = [r for r in control if (frac(r, "detected") or (0, 0))[0] > 0]

    return {
        "total": total,
        "compiled": compiled,
        "fp": fp,
        "latencies": sorted(latencies),
        "covered": [b for b in REAL_BUGS if detected_by_bug[b]],
        "missed": [b for b in REAL_BUGS if not detected_by_bug[b]],
        "control": control,
        "control_fired": control_fired,
    }


def report(m, title):
    print(title)
    print("-" * 58)
    print("Tests scored                %d" % m["total"])
    print("Test Compilability          %d/%d  (%.0f%%)"
          % (len(m["compiled"]), m["total"], 100.0 * len(m["compiled"]) / m["total"]))
    if m["compiled"]:
        print("False Positive Rate         %d/%d  (%.0f%%)  fired on CLEAN"
              % (len(m["fp"]), len(m["compiled"]),
                 100.0 * len(m["fp"]) / len(m["compiled"])))
    print("Bug Detection Rate          %d/%d bugs  (%.0f%%)"
          % (len(m["covered"]), len(REAL_BUGS),
             100.0 * len(m["covered"]) / len(REAL_BUGS)))
    lat = m["latencies"]
    if lat:
        print("Detection Latency (median)  round %d  (min %d, max %d)"
              % (lat[len(lat) // 2], lat[0], lat[-1]))
    else:
        print("Detection Latency           n/a")
    if m["control"]:
        print("A3 control                  %d/%d tests wrongly flagged it"
              % (len(m["control_fired"]), len(m["control"])))
    else:
        print("A3 control                  not yet run")
    print()
    print("caught:  %s" % (", ".join(m["covered"]) or "none"))
    print("missed:  %s" % (", ".join(m["missed"]) or "none"))


shown = os.path.relpath(path, ROOT)
if shown.startswith(".."):
    shown = path

if by_model:
    present = sorted({arm(r) for r in rows})
    per = {a: metrics([r for r in rows if arm(r) == a]) for a in present}

    def pct(n, d):
        return "%d/%d (%.0f%%)" % (n, d, 100.0 * n / d) if d else "n/a"

    def med(a):
        lat = per[a]["latencies"]
        return "round %d" % lat[len(lat) // 2] if lat else "n/a"

    table = [["metric"] + present]
    table.append(["Tests scored"] + [str(per[a]["total"]) for a in present])
    table.append(["Test Compilability"]
                 + [pct(len(per[a]["compiled"]), per[a]["total"]) for a in present])
    table.append(["False Positive Rate"]
                 + [pct(len(per[a]["fp"]), len(per[a]["compiled"])) for a in present])
    table.append(["Bug Detection Rate"]
                 + [pct(len(per[a]["covered"]), len(REAL_BUGS)) for a in present])
    table.append(["Detection Latency (med)"] + [med(a) for a in present])
    table.append(["A3 control fired"]
                 + [pct(len(per[a]["control_fired"]), len(per[a]["control"]))
                    for a in present])

    # size every column from what actually goes in it, so cells cannot collide
    widths = [max(len(row[c]) for row in table) + 2 for c in range(len(table[0]))]
    print("Phase 3 metrics by model  (%s)" % shown)
    print("-" * (sum(widths) - 2))
    for i, row in enumerate(table):
        print("".join(cell.ljust(widths[c]) for c, cell in enumerate(row)).rstrip())
        if i == 0:
            print("-" * (sum(widths) - 2))
    print()
    for a in present:
        print("%-8s caught:  %s" % (a, ", ".join(per[a]["covered"]) or "none"))
        print("%-8s missed:  %s" % (a, ", ".join(per[a]["missed"]) or "none"))
    # a bug only one arm finds is the interesting cell of the comparison
    if len(present) == 2:
        x, y = present
        cx, cy = set(per[x]["covered"]), set(per[y]["covered"])
        print()
        print("only %-8s %s" % (x + ":", ", ".join(sorted(cx - cy)) or "none"))
        print("only %-8s %s" % (y + ":", ", ".join(sorted(cy - cx)) or "none"))
        print("both:         %s" % (", ".join(sorted(cx & cy)) or "none"))
else:
    if only_model:
        report(metrics(rows), "Phase 3 metrics  (%s, model=%s)" % (shown, only_model))
    else:
        if len(arms) > 1:
            sys.stderr.write("WARNING: %d model arms in this file (%s) and they are "
                             "being pooled into one table. Pass --by-model for the "
                             "comparison, or --model NAME for one arm.\n"
                             % (len(arms), ", ".join(arms)))
        report(metrics(rows), "Phase 3 metrics  (%s)" % shown)

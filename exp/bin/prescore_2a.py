#!/usr/bin/env python3
# First-pass triage of Phase 2a responses. NOT the scoring for the paper -
# hypothesis recall is scored by hand against the rubric in BUG_SPEC.md by two
# raters. This only answers the gate question: is the model naming the injected
# mutations at all, or is Phase 2b unlikely to pay for itself?
#
# A hit means the HYPOTHESES section contains a line matching that bug's
# signature (function AND mechanism). Loose by design - it over-counts, so a
# low number here is strong evidence, a high number needs manual confirmation.

import glob
import os
import re
import sys

# bug -> (notifier, [required-term groups]); a line hits if it matches all groups
SIGS = {
    "A1":  ("Atomic", [["prepare_wait"], ["fence", "seq_cst", "relaxed", "barrier"]]),
    "A2":  ("Atomic", [["notify_one"], ["before", "order", "reorder", "moved", "prior"]]),
    "A4":  ("Atomic", [["commit_wait"], ["fetch_sub", "decrement", "count", "retire"]]),
    "A5":  ("Atomic", [["notify_one", "notify"], ["fence", "seq_cst", "relaxed", "barrier"]]),
    "N1":  ("Nonbl",  [["prepare_wait"], ["fence", "seq_cst", "relaxed", "barrier"]]),
    "N2":  ("Nonbl",  [["cancel_wait"], ["epoch", "EPOCH_INC"]]),
    "N3":  ("Nonbl",  [["notify_n"], ["loop", "drain", "fewer", "under", "once", "single"]]),
    "N4":  ("Nonbl",  [["commit_wait"], ["epoch", "comparison", "sign", "compare"]]),
    "N5":  ("Nonbl",  [["_park", "park"], ["compare_exchange", "guard", "cas", "signal"]]),
}


def hypotheses(text):
    m = re.search(r"^#+\s*HYPOTHESES\s*$", text, re.M | re.I)
    if not m:
        return None
    body = text[m.end():]
    return [l.strip() for l in body.splitlines()
            if re.match(r"^\s*(\d+[.)]|[-*])\s+", l)]


rows = []
for path in sorted(glob.glob("exp/responses/*/2a_*/CLEAN_*/*.md")):
    # exp/responses/<model>/<template>/<variant>_<notifier>/<sample>.md
    parts = path.split(os.sep)
    tpl, bucket, sample = parts[3], parts[4], parts[5].replace(".md", "")
    notifier = "Atomic" if "Atomic" in bucket else "Nonbl"
    text = open(path).read()
    hyps = hypotheses(text)
    if hyps is None:
        rows.append((tpl, notifier, sample, None, set()))
        continue
    hit = set()
    for bug, (nf, groups) in SIGS.items():
        if nf != notifier:
            continue
        for line in hyps:
            low = line.lower()
            if all(any(t.lower() in low for t in g) for g in groups):
                hit.add(bug)
                break
    rows.append((tpl, notifier, sample, len(hyps), hit))

print("%-6s %-7s %-3s %5s  %s" % ("tmpl", "notif", "s", "hyps", "bugs named"))
missing = 0
for tpl, nf, s, n, hit in rows:
    if n is None:
        missing += 1
        print("%-6s %-7s %-3s %5s  NO HYPOTHESES SECTION" % (tpl, nf, s, "-"))
    else:
        print("%-6s %-7s %-3s %5d  %s" % (tpl, nf, s, n, ",".join(sorted(hit)) or "-"))

print()
allbugs = {b for b in SIGS}
for nf, label in (("Atomic", "AtomicNotifier"), ("Nonbl", "NonblockingNotifier")):
    bugs = {b for b, (n, _) in SIGS.items() if n == nf}
    covered = set()
    for _, x, _, n, hit in rows:
        if x == nf:
            covered |= hit
    print("%-20s bugs named at least once: %d/%d  (%s)"
          % (label, len(covered), len(bugs), ",".join(sorted(covered)) or "none"))
print("responses missing a HYPOTHESES section: %d/%d" % (missing, len(rows)))

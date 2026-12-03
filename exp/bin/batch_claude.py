#!/usr/bin/env python3
# Submits every pending prompt for a phase as one Batch API job (50% of list
# price) and writes the replies into exp/responses/.
#
# Batch is the right shape for phases 2a and 2b: every prompt is independent
# and known up front, and nothing needs an interactive reply. Phase 2c is
# iterative, so it stays on call_claude.py.
#
# usage:
#   batch_claude.py submit --phase 2a            -> creates a batch, saves its id
#   batch_claude.py status                       -> polls the saved batch
#   batch_claude.py collect                      -> writes responses + spend rows
#
# Budget: refuses to submit if the estimated cost would cross EXP_BUDGET_USD.

import argparse
import csv
import json
import os
import sys
import time

import anthropic
from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
from anthropic.types.messages.batch_create_params import Request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MANIFEST = os.path.join(ROOT, "exp", "results", "manifest.csv")
SPEND = os.path.join(ROOT, "exp", "results", "spend.csv")
STATE = os.path.join(ROOT, "exp", "results", "batches.json")

# One entry per Claude arm, keyed by the label used in exp/responses/<label>/
# and as the test-name prefix. Prices are list price, USD per MTok.
#  - "claude" is the original arm and keeps the original ledger and state file;
#    every other arm gets spend_<label>.csv and batches_<label>.json, so each
#    arm has its own budget cap.
#  - Haiku 4.5 does not accept adaptive thinking or an effort level, so it runs
#    with a fixed thinking budget instead. Report that difference.
ARMS = {
    "claude": dict(model="claude-opus-5", price=(5, 25), max_tokens=32000,
                   thinking={"type": "adaptive"}, budget=200),
    "sonnet": dict(model="claude-sonnet-5-5", price=(2, 10), max_tokens=32000,
                   thinking={"type": "adaptive"}, budget=75),
    "haiku": dict(model="claude-haiku-4-5", price=(1, 5), max_tokens=48000,
                  thinking={"type": "enabled", "budget_tokens": 32000}, budget=75),
}
LABEL = "claude"                 # set from --label below
MODEL = ARMS[LABEL]["model"]
IN_PRICE, OUT_PRICE = 5 / 1e6, 25 / 1e6
BATCH_DISCOUNT = 0.5
EST_OUT_TOKENS = 28000          # measured on pilot calls, thinking dominates


def load_env():
    path = os.path.join(ROOT, "exp", ".env")
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, _, v = line.partition("=")
                    os.environ.setdefault(k.strip(), v.strip())


def spent_so_far():
    if not os.path.exists(SPEND):
        return 0.0
    total = 0.0
    with open(SPEND) as f:
        next(f, None)
        for line in f:
            p = line.rstrip("\n").split(",")
            if len(p) >= 6:
                try:
                    total += float(p[5])
                except ValueError:
                    pass
    return total


def record(rows):
    new = not os.path.exists(SPEND)
    with open(SPEND, "a") as f:
        if new:
            f.write("timestamp,model,input_tokens,output_tokens,effort,cost_usd,prompt\n")
        for r in rows:
            f.write("%s,%s,%d,%d,%s,%.4f,%s\n" % r)


def load_state():
    return json.load(open(STATE)) if os.path.exists(STATE) else {}


def save_state(s):
    json.dump(s, open(STATE, "w"), indent=2)


def pending(phase):
    """Manifest rows for this arm whose response file does not exist yet."""
    out = []
    seen = set()
    with open(MANIFEST) as f:
        for r in csv.DictReader(f):
            # the manifest carries every arm of the comparison; this driver
            # owns only the Claude rows. Arms added after the manifest was
            # generated reuse the "claude" rows with their own response tree,
            # so every arm sees byte-identical prompts.
            if r["model"] != "claude":
                continue
            if LABEL != "claude":
                r["model"] = LABEL
                r["response"] = r["response"].replace(
                    "exp/responses/claude/", "exp/responses/%s/" % LABEL, 1)
            if phase and r["phase"] != phase:
                continue
            dest = os.path.join(ROOT, r["response"])
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                continue
            # custom_id must be unique and <=64 chars
            cid = "%s-%s-%s-%s-%s" % (r["model"], r["template"], r["variant"],
                                      r["notifier"][:4], r["sample"])
            if cid in seen:
                continue
            seen.add(cid)
            out.append((cid, r))
    return out


def cmd_submit(a):
    rows = pending(a.phase)
    if not rows:
        print("nothing pending for phase %s" % a.phase)
        return

    est_in = sum(os.path.getsize(os.path.join(ROOT, r["prompt"])) / 3.6 for _, r in rows)
    est = (est_in * IN_PRICE + len(rows) * EST_OUT_TOKENS * OUT_PRICE) * BATCH_DISCOUNT
    already = spent_so_far()

    print("phase %s: %d requests, estimated $%.2f (batch rate)" % (a.phase, len(rows), est))
    print("ledger: $%.2f spent, cap $%.2f" % (already, a.budget))
    if already + est > a.budget:
        sys.exit("BUDGET STOP: $%.2f + est $%.2f would exceed the $%.2f cap."
                 % (already, est, a.budget))
    if a.dry_run:
        print("dry run - not submitting")
        return

    reqs = []
    for cid, r in rows:
        with open(os.path.join(ROOT, r["prompt"])) as f:
            prompt = f.read()
        reqs.append(Request(
            custom_id=cid,
            params=MessageCreateParamsNonStreaming(
                model=MODEL,
                max_tokens=a.max_tokens or ARMS[LABEL]["max_tokens"],
                thinking=ARMS[LABEL]["thinking"],
                messages=[{"role": "user", "content": prompt}],
            ),
        ))

    batch = client.messages.batches.create(requests=reqs)
    state = load_state()
    state[batch.id] = {"phase": a.phase, "count": len(reqs), "estimate": round(est, 2),
                       "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "map": {cid: r["response"] for cid, r in rows}}
    save_state(state)
    print("submitted batch %s (%d requests)" % (batch.id, len(reqs)))
    print("poll with: batch_claude.py status")


def cmd_status(a):
    state = load_state()
    if not state:
        print("no batches submitted yet")
        return
    for bid, info in state.items():
        b = client.messages.batches.retrieve(bid)
        c = b.request_counts
        print("%s  phase=%s  %s  ok=%d err=%d processing=%d"
              % (bid, info["phase"], b.processing_status,
                 c.succeeded, c.errored, c.processing))


def cmd_collect(a):
    state = load_state()
    written = 0
    spend_rows = []
    for bid, info in state.items():
        if info.get("collected"):
            continue
        b = client.messages.batches.retrieve(bid)
        if b.processing_status != "ended":
            print("%s still %s - skipping" % (bid, b.processing_status))
            continue
        # results are only kept for 29 days; an old batch has nothing to read
        if not b.results_url:
            print("%s results no longer available - skipping" % bid)
            continue
        for result in client.messages.batches.results(bid):
            dest_rel = info["map"].get(result.custom_id)
            if not dest_rel:
                continue
            kind = result.result.type
            if kind != "succeeded":
                print("  %s: %s" % (result.custom_id, kind))
                continue
            msg = result.result.message
            cost = (msg.usage.input_tokens * IN_PRICE
                    + msg.usage.output_tokens * OUT_PRICE) * BATCH_DISCOUNT
            spend_rows.append((time.strftime("%Y-%m-%dT%H:%M:%S"), msg.model,
                               msg.usage.input_tokens, msg.usage.output_tokens,
                               "batch", cost, result.custom_id))

            if msg.stop_reason == "refusal":
                print("  %s: REFUSAL - recorded, not retried" % result.custom_id)
                continue
            # A max_tokens stop is unusable even when some text came back: the
            # answer is truncated mid-sentence and loses the HYPOTHESES section
            # the scoring depends on. Leave it pending so a retry picks it up.
            if msg.stop_reason == "max_tokens":
                print("  %s: truncated (out=%d) - leaving pending for retry"
                      % (result.custom_id, msg.usage.output_tokens))
                continue
            text = "".join(blk.text for blk in msg.content if blk.type == "text")
            if not text.strip():
                # usually stop_reason == max_tokens: thinking consumed the whole
                # budget and no answer was emitted. Billed anyway. Retry higher.
                print("  %s: empty reply (stop=%s, out=%d) - retry with more tokens"
                      % (result.custom_id, msg.stop_reason, msg.usage.output_tokens))
                continue
            dest = os.path.join(ROOT, dest_rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w") as f:
                f.write(text)
            written += 1
    if spend_rows:
        record(spend_rows)
    save_state(state)
    print("wrote %d responses; ledger now $%.2f" % (written, spent_so_far()))


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("submit"); p.add_argument("--phase", required=True)
p.add_argument("--max-tokens", type=int, default=None)
p.add_argument("--dry-run", action="store_true")
sub.add_parser("status")
sub.add_parser("collect")
ap.add_argument("--label", default="claude", choices=sorted(ARMS),
                help="which Claude arm to run (see ARMS)")
ap.add_argument("--budget", type=float, default=None)
a = ap.parse_args()

LABEL = a.label
MODEL = ARMS[LABEL]["model"]
IN_PRICE, OUT_PRICE = (x / 1e6 for x in ARMS[LABEL]["price"])
if LABEL != "claude":
    SPEND = os.path.join(ROOT, "exp", "results", "spend_%s.csv" % LABEL)
    STATE = os.path.join(ROOT, "exp", "results", "batches_%s.json" % LABEL)
if a.budget is None:
    a.budget = float(os.environ.get("EXP_BUDGET_USD", ARMS[LABEL]["budget"]))

load_env()
if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit("ANTHROPIC_API_KEY not set and exp/.env has no key")
client = anthropic.Anthropic()

{"submit": cmd_submit, "status": cmd_status, "collect": cmd_collect}[a.cmd](a)

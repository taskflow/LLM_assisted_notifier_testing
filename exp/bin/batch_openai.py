#!/usr/bin/env python3
# Submits every pending GPT prompt for a phase as one Batch API job (50% of list
# price) and writes the replies into exp/responses/gpt/.
#
# The GPT mirror of batch_claude.py. Same three subcommands, same state file
# shape, same budget guard, same rule that a truncated or empty reply is left
# pending rather than banked. Keep the two in step: a difference between the
# arms that is not the model is a confound.
#
# OpenAI batches take a JSONL file of /v1/responses requests rather than an
# in-memory list, so submit uploads one; that is the only structural difference.
#
# usage:
#   batch_openai.py submit --phase 2a            -> creates a batch, saves its id
#   batch_openai.py status                       -> polls the saved batches
#   batch_openai.py collect                      -> writes responses + spend rows

import argparse
import csv
import io
import json
import os
import sys
import time

from openai import OpenAI

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MANIFEST = os.path.join(ROOT, "exp", "results", "manifest.csv")
SPEND = os.path.join(ROOT, "exp", "results", "spend_openai.csv")
STATE = os.path.join(ROOT, "exp", "results", "batches_openai.json")

MODEL = "gpt-5.5-2026-04-23"
IN_PRICE, OUT_PRICE = 5 / 1e6, 30 / 1e6     # <272K context tier
BATCH_DISCOUNT = 0.5
EST_OUT_TOKENS = 9000           # measured on pilot calls, reasoning dominates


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


def already_billed():
    """custom_ids already in the ledger, so a re-run of collect cannot double-bill."""
    seen = set()
    if os.path.exists(SPEND):
        with open(SPEND) as f:
            next(f, None)
            for line in f:
                p = line.rstrip("\n").split(",")
                if len(p) >= 7:
                    seen.add(p[6])
    return seen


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
    """Manifest rows for model 'gpt' whose response file does not exist yet."""
    out = []
    seen = set()
    with open(MANIFEST) as f:
        for r in csv.DictReader(f):
            if r["model"] != "gpt":
                continue
            if phase and r["phase"] != phase:
                continue
            dest = os.path.join(ROOT, r["response"])
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                continue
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

    est_in = sum(os.path.getsize(os.path.join(ROOT, r["prompt"])) / 4.8 for _, r in rows)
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

    buf = io.StringIO()
    for cid, r in rows:
        with open(os.path.join(ROOT, r["prompt"])) as f:
            prompt = f.read()
        buf.write(json.dumps({
            "custom_id": cid,
            "method": "POST",
            "url": "/v1/responses",
            "body": {
                "model": MODEL,
                "max_output_tokens": a.max_tokens,
                "input": [{"role": "user", "content": prompt}],
            },
        }) + "\n")

    up = client.files.create(
        file=("batch_%s.jsonl" % a.phase, buf.getvalue().encode()), purpose="batch")
    batch = client.batches.create(input_file_id=up.id, endpoint="/v1/responses",
                                  completion_window="24h")
    state = load_state()
    state[batch.id] = {"phase": a.phase, "count": len(rows), "estimate": round(est, 2),
                       "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "map": {cid: r["response"] for cid, r in rows}}
    save_state(state)
    print("submitted batch %s (%d requests)" % (batch.id, len(rows)))
    print("poll with: batch_openai.py status")


def cmd_status(a):
    state = load_state()
    if not state:
        print("no batches submitted yet")
        return
    for bid, info in state.items():
        b = client.batches.retrieve(bid)
        c = b.request_counts
        print("%s  phase=%s  %s  total=%d ok=%d err=%d"
              % (bid, info["phase"], b.status, c.total, c.completed, c.failed))


def cmd_collect(a):
    state = load_state()
    written = 0
    spend_rows = []
    billed = already_billed()
    for bid, info in state.items():
        if info.get("collected"):
            continue
        b = client.batches.retrieve(bid)
        if b.status != "completed":
            print("%s still %s - skipping" % (bid, b.status))
            continue
        if not b.output_file_id:
            print("%s has no output file" % bid)
            continue
        body = client.files.content(b.output_file_id).text
        for line in body.splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            dest_rel = info["map"].get(rec.get("custom_id"))
            if not dest_rel:
                continue
            if rec.get("error") or rec["response"]["status_code"] != 200:
                print("  %s: error %s" % (rec.get("custom_id"), rec.get("error")))
                continue
            resp = rec["response"]["body"]
            usage = resp.get("usage") or {}
            in_tok = usage.get("input_tokens", 0)
            out_tok = usage.get("output_tokens", 0)
            cost = (in_tok * IN_PRICE + out_tok * OUT_PRICE) * BATCH_DISCOUNT
            if rec["custom_id"] not in billed:
                spend_rows.append((time.strftime("%Y-%m-%dT%H:%M:%S"),
                                   resp.get("model", MODEL), in_tok, out_tok,
                                   "batch", cost, rec["custom_id"]))
                billed.add(rec["custom_id"])

            text, refusal = "", None
            for item in resp.get("output", []):
                if item.get("type") != "message":
                    continue
                for c in item.get("content", []):
                    if c.get("type") == "output_text":
                        text += c.get("text", "")
                    elif c.get("type") == "refusal":
                        refusal = c.get("refusal")

            if refusal:
                print("  %s: REFUSAL - recorded, not retried" % rec["custom_id"])
                continue
            # Truncated answers lose the section the scoring depends on, so they
            # are worth less than nothing. Leave them pending for a retry.
            if resp.get("status") == "incomplete":
                print("  %s: truncated (%s, out=%d) - leaving pending for retry"
                      % (rec["custom_id"],
                         (resp.get("incomplete_details") or {}).get("reason", "?"), out_tok))
                continue
            if not text.strip():
                # usually reasoning consumed the whole budget and no answer was
                # emitted. Billed anyway. Retry higher.
                print("  %s: empty reply (status=%s, out=%d) - retry with more tokens"
                      % (rec["custom_id"], resp.get("status"), out_tok))
                continue
            dest = os.path.join(ROOT, dest_rel)
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "w") as f:
                f.write(text)
            written += 1
        # only now: a partially-read batch must stay collectable
        info["collected"] = True
    if spend_rows:
        record(spend_rows)
    save_state(state)
    print("wrote %d responses; ledger now $%.2f" % (written, spent_so_far()))


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("submit"); p.add_argument("--phase", required=True)
p.add_argument("--max-tokens", type=int, default=32000)
p.add_argument("--dry-run", action="store_true")
sub.add_parser("status")
sub.add_parser("collect")
ap.add_argument("--budget", type=float,
                default=float(os.environ.get("EXP_BUDGET_USD_OPENAI", "150")))
a = ap.parse_args()

load_env()
if not os.environ.get("OPENAI_API_KEY"):
    sys.exit("OPENAI_API_KEY not set and exp/.env has no key")
client = OpenAI()

{"submit": cmd_submit, "status": cmd_status, "collect": cmd_collect}[a.cmd](a)

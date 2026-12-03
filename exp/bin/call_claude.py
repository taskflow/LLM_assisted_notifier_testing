#!/usr/bin/env python3
# Sends one prompt to Claude and writes the reply to stdout.
#
# Used as a model command in exp/models.txt:
#   claude  exp/.venv/bin/python exp/bin/call_claude.py {PROMPT}
#
# Experiment notes:
#  - Model is pinned to claude-opus-5 so runs are reproducible and the model id
#    can be reported. Override with --model if comparing versions.
#  - Sampling parameters (temperature, top_p, top_k) were removed on Opus 5 and
#    return 400, so the samples in this study vary only by the model's own
#    nondeterminism. There is no temperature knob to hold fixed - say so in the
#    methods section rather than reporting "temperature = X".
#  - Refusal fallbacks are deliberately NOT enabled. They would silently re-run
#    a declined request on a different model, which would corrupt the data: the
#    model is the independent variable here. A refusal is recorded as a refusal.
#  - Streaming is used because the 2b prompts are ~25KB and replies can be long;
#    a non-streaming call at this max_tokens risks an HTTP timeout.

import argparse
import os
import sys
import time

import anthropic

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def load_env():
    # keep the key out of the shell history and out of git
    path = os.path.join(ROOT, "exp", ".env")
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, _, v = line.partition("=")
                    os.environ.setdefault(k.strip(), v.strip())


ap = argparse.ArgumentParser()
ap.add_argument("prompt_file")
ap.add_argument("--model", default="claude-opus-5")
ap.add_argument("--max-tokens", type=int, default=32000)
ap.add_argument("--effort", default=None,
                help="low|medium|high|xhigh|max (default: the API default, high)")
ap.add_argument("--budget", type=float,
                default=float(os.environ.get("EXP_BUDGET_USD", "200")),
                help="hard cap on cumulative spend across all calls (USD)")
ap.add_argument("--batch-discount", action="store_true",
                help="price this call at the Batch API's 50%% rate")
a = ap.parse_args()

# claude-opus-5 list price, USD per token
IN_PRICE, OUT_PRICE = 5 / 1e6, 25 / 1e6
SPEND_LOG = os.path.join(ROOT, "exp", "results", "spend.csv")


def spent_so_far():
    if not os.path.exists(SPEND_LOG):
        return 0.0
    total = 0.0
    with open(SPEND_LOG) as f:
        next(f, None)
        for line in f:
            parts = line.rstrip("\n").split(",")
            if len(parts) >= 6:
                try:
                    total += float(parts[5])
                except ValueError:
                    pass
    return total


def record(model, in_tok, out_tok, cost, prompt_file):
    new = not os.path.exists(SPEND_LOG)
    with open(SPEND_LOG, "a") as f:
        if new:
            f.write("timestamp,model,input_tokens,output_tokens,effort,cost_usd,prompt\n")
        f.write("%s,%s,%d,%d,%s,%.4f,%s\n"
                % (time.strftime("%Y-%m-%dT%H:%M:%S"), model, in_tok, out_tok,
                   a.effort or "default", cost, os.path.basename(prompt_file)))

load_env()
if not os.environ.get("ANTHROPIC_API_KEY"):
    sys.exit("ANTHROPIC_API_KEY not set and exp/.env has no key")

with open(a.prompt_file) as f:
    prompt = f.read()

# Reserve the cost of the call we are about to make. A purely reactive check
# ("have we already overspent?") always lets one more call through, and at
# ~$0.70 each that is not a rounding error.
EXPECTED = {"low": 0.10, "medium": 0.30}.get(a.effort or "", 0.80)
already = spent_so_far()
if already + EXPECTED > a.budget:
    sys.exit("BUDGET STOP: $%.2f spent, next call ~$%.2f, cap $%.2f "
             "(ledger: exp/results/spend.csv). Raise --budget or EXP_BUDGET_USD."
             % (already, EXPECTED, a.budget))

client = anthropic.Anthropic()

kwargs = dict(
    model=a.model,
    max_tokens=a.max_tokens,
    thinking={"type": "adaptive"},
    messages=[{"role": "user", "content": prompt}],
)
if a.effort:
    kwargs["output_config"] = {"effort": a.effort}

try:
    with client.messages.stream(**kwargs) as stream:
        response = stream.get_final_message()
except anthropic.APIStatusError as e:
    sys.exit("API error %s: %s" % (e.status_code, e.message))
except anthropic.APIConnectionError as e:
    sys.exit("connection error: %s" % e)

if response.stop_reason == "refusal":
    cat = getattr(response.stop_details, "category", None)
    sys.exit("REFUSAL (category=%s) - recorded as a refusal, not retried" % cat)

for block in response.content:
    if block.type == "text":
        sys.stdout.write(block.text)
sys.stdout.write("\n")

in_tok = response.usage.input_tokens
out_tok = response.usage.output_tokens
cost = in_tok * IN_PRICE + out_tok * OUT_PRICE
if a.batch_discount:
    cost *= 0.5
record(response.model, in_tok, out_tok, cost, a.prompt_file)

sys.stderr.write("model=%s in=%d out=%d stop=%s  $%.3f  (total $%.2f / $%.0f)\n"
                 % (response.model, in_tok, out_tok, response.stop_reason,
                    cost, already + cost, a.budget))

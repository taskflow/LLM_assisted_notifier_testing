#!/usr/bin/env python3
# Sends one prompt to OpenAI and writes the reply to stdout.
#
# The GPT arm of the model comparison. Deliberately a mirror of call_claude.py:
# same prompt file, same single user message, no system prompt, same spend
# ledger shape, same budget guard. Anything that differs between the two arms
# is a confound, so keep them in step.
#
# Used as a model command in exp/models.txt:
#   gpt  exp/.venv/bin/python exp/bin/call_openai.py {PROMPT}
#
# Experiment notes:
#  - Model is pinned to a dated snapshot so runs are reproducible and the exact
#    id can be reported. "gpt-5.5" without the date is a moving target.
#  - No temperature/top_p is sent. The reasoning models reject them, and the
#    Claude arm has no temperature knob either, so both arms vary only by the
#    model's own nondeterminism. Report that, not "temperature = X".
#  - Reasoning effort is left at the API default to match the Claude arm, which
#    ran at its default effort. Override with --effort, but fix it for the whole
#    study and report it; do not vary it between models.
#  - Refusal fallbacks are deliberately NOT enabled. A refusal is recorded as a
#    refusal. The model is the independent variable.
#  - Streaming is used because the 2b prompts are ~8KB and replies can be long;
#    a non-streaming call at this max_output_tokens risks an HTTP timeout.
#  - Reasoning tokens are billed as output and are included in output_tokens,
#    same as Claude's thinking tokens. The two ledgers are comparable.

import argparse
import os
import sys
import time

from openai import OpenAI, APIStatusError, APIConnectionError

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
ap.add_argument("--model", default="gpt-5.5-2026-04-23")
ap.add_argument("--max-tokens", type=int, default=32000)
ap.add_argument("--effort", default=None,
                help="minimal|low|medium|high (default: the API default)")
ap.add_argument("--budget", type=float,
                default=float(os.environ.get("EXP_BUDGET_USD_OPENAI", "150")),
                help="hard cap on cumulative spend across all OpenAI calls (USD)")
ap.add_argument("--batch-discount", action="store_true",
                help="price this call at the Batch API's 50%% rate")
a = ap.parse_args()

# gpt-5.5 list price, USD per token, <272K context tier
IN_PRICE, OUT_PRICE = 5 / 1e6, 30 / 1e6
SPEND_LOG = os.path.join(ROOT, "exp", "results", "spend_openai.csv")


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
if not os.environ.get("OPENAI_API_KEY"):
    sys.exit("OPENAI_API_KEY not set and exp/.env has no key")

with open(a.prompt_file) as f:
    prompt = f.read()

# Reserve the cost of the call we are about to make. A purely reactive check
# ("have we already overspent?") always lets one more call through, and at
# ~$0.80 each that is not a rounding error.
EXPECTED = {"minimal": 0.05, "low": 0.15, "medium": 0.40}.get(a.effort or "", 0.80)
already = spent_so_far()
if already + EXPECTED > a.budget:
    sys.exit("BUDGET STOP: $%.2f spent, next call ~$%.2f, cap $%.2f "
             "(ledger: exp/results/spend_openai.csv). "
             "Raise --budget or EXP_BUDGET_USD_OPENAI."
             % (already, EXPECTED, a.budget))

client = OpenAI()

kwargs = dict(
    model=a.model,
    max_output_tokens=a.max_tokens,
    input=[{"role": "user", "content": prompt}],
)
if a.effort:
    kwargs["reasoning"] = {"effort": a.effort}

try:
    with client.responses.stream(**kwargs) as stream:
        response = stream.get_final_response()
except APIStatusError as e:
    sys.exit("API error %s: %s" % (e.status_code, e))
except APIConnectionError as e:
    sys.exit("connection error: %s" % e)

# A refusal arrives as a refusal content part rather than a stop reason.
refusals = [c.refusal
            for item in response.output if getattr(item, "type", None) == "message"
            for c in getattr(item, "content", [])
            if getattr(c, "type", None) == "refusal"]

in_tok = response.usage.input_tokens
out_tok = response.usage.output_tokens
reason_tok = getattr(response.usage.output_tokens_details, "reasoning_tokens", 0)
cost = in_tok * IN_PRICE + out_tok * OUT_PRICE
if a.batch_discount:
    cost *= 0.5
record(response.model, in_tok, out_tok, cost, a.prompt_file)

if refusals:
    sys.exit("REFUSAL - recorded as a refusal, not retried: %s" % refusals[0])

text = response.output_text
# A max_output_tokens stop is unusable even when some text came back: the answer
# is truncated mid-sentence and loses the section the scoring depends on. Exit
# non-zero so run_models.py leaves the run pending instead of banking a stub.
incomplete = getattr(response, "incomplete_details", None)
if response.status == "incomplete":
    sys.exit("INCOMPLETE (%s, out=%d reasoning=%d) - left pending for retry"
             % (getattr(incomplete, "reason", "?"), out_tok, reason_tok))
if not text.strip():
    sys.exit("EMPTY reply (status=%s, out=%d reasoning=%d) - reasoning consumed "
             "the whole budget; retry with more tokens" % (response.status, out_tok, reason_tok))

sys.stdout.write(text)
sys.stdout.write("\n")

sys.stderr.write("model=%s in=%d out=%d (reasoning=%d) status=%s  $%.3f  "
                 "(total $%.2f / $%.0f)\n"
                 % (response.model, in_tok, out_tok, reason_tok, response.status,
                    cost, already + cost, a.budget))

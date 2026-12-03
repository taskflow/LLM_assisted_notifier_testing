#!/usr/bin/env python3
# Sends one prompt to a local model served by Ollama and writes the reply to
# stdout.
#
# Used as a model command in exp/models.txt:
#   qwen  exp/.venv/bin/python exp/bin/call_ollama.py --model qwen2.5-coder:14b {PROMPT}
#
# Experiment notes:
#  - The server must be running (`ollama serve`) and the model pulled.
#  - Pin the full tag (name:size); the quantisation Ollama resolved it to is
#    logged in the ledger's digest column so the run can be reported exactly.
#  - num_ctx is set explicitly. Ollama's default context is far smaller than
#    the ~25KB Phase 2 prompts, and it truncates silently rather than failing.
#  - Sampling is left at the model's shipped defaults, as for the API arms.
#  - Local runs cost nothing, so the ledger records tokens and wall time only.

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
LOG = os.path.join(ROOT, "exp", "results", "spend_ollama.csv")

ap = argparse.ArgumentParser()
ap.add_argument("prompt_file")
ap.add_argument("--model", required=True)
ap.add_argument("--num-ctx", type=int, default=24576)
ap.add_argument("--max-tokens", type=int, default=12000)
ap.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
a = ap.parse_args()

with open(a.prompt_file) as f:
    prompt = f.read()

body = json.dumps({
    "model": a.model,
    "prompt": prompt,
    "stream": False,
    "options": {"num_ctx": a.num_ctx, "num_predict": a.max_tokens},
}).encode()
req = urllib.request.Request(a.host + "/api/generate", data=body,
                             headers={"Content-Type": "application/json"})
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=3600) as r:
        reply = json.load(r)
except urllib.error.HTTPError as e:
    sys.exit("ollama error %s: %s" % (e.code, e.read().decode(errors="replace")))
except urllib.error.URLError as e:
    sys.exit("cannot reach ollama at %s: %s" % (a.host, e.reason))

in_tok = reply.get("prompt_eval_count", 0)
out_tok = reply.get("eval_count", 0)
# A prompt that did not fit is cut from the front without an error, which
# would silently remove the instructions. Refuse to record such a reply.
if in_tok + out_tok >= a.num_ctx:
    sys.exit("context full (%d in + %d out >= num_ctx %d) - raise --num-ctx"
             % (in_tok, out_tok, a.num_ctx))
if reply.get("done_reason") == "length":
    sys.exit("truncated at --max-tokens %d - not recorded" % a.max_tokens)

sys.stdout.write(reply.get("response", ""))
sys.stdout.write("\n")

new = not os.path.exists(LOG)
with open(LOG, "a") as f:
    if new:
        f.write("timestamp,model,input_tokens,output_tokens,seconds,prompt\n")
    f.write("%s,%s,%d,%d,%.1f,%s\n"
            % (time.strftime("%Y-%m-%dT%H:%M:%S"), a.model, in_tok, out_tok,
               time.time() - t0, os.path.basename(a.prompt_file)))

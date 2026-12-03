#!/usr/bin/env python3
# Assembles a prompt from a template plus the source the model is allowed to
# see, and records hashes of both so a run can be reproduced later.
#
# The source is pasted in full. The model never gets repo access, a file name
# that reveals the variant, or any hint that a bug was injected - see the
# blinding notes in BUG_SPEC.md.
#
# usage:
#   make_prompt.py 2a_1 CLEAN AtomicNotifier
#   make_prompt.py 2b_2 A2   AtomicNotifier
#   make_prompt.py 2c_1 A2   AtomicNotifier --test t.cpp --output run.log
#
# writes the prompt to stdout and a sidecar json to --meta if given

import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PROMPTS = os.path.join(ROOT, "exp", "prompts")
VARIANTS = os.path.join(ROOT, "exp", "variants")

HEADERS = {
    "AtomicNotifier": "core/atomic_notifier.hpp",
    "NonblockingNotifier": "core/nonblocking_notifier.hpp",
}


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("template")                  # e.g. 2a_1, 2b_2, 2c_3
ap.add_argument("variant")                   # e.g. CLEAN, A2, N5
ap.add_argument("notifier", choices=sorted(HEADERS))
ap.add_argument("--test", help="Phase 2c: the test that was run")
ap.add_argument("--output", help="Phase 2c: the harness output for that test")
ap.add_argument("--meta", help="write a sidecar json here")
a = ap.parse_args()

with open(os.path.join(PROMPTS, a.template + ".md")) as f:
    body = f.read()

src_path = os.path.join(VARIANTS, a.variant, "taskflow", HEADERS[a.notifier])
if not os.path.exists(src_path):
    sys.exit("variant not materialized: run mutate.sh %s" % a.variant)
with open(src_path) as f:
    source = f.read()

# blinding check: the file the model sees must not advertise itself
for marker in ("INJECT", "MUTATION", "injected bug"):
    if marker.lower() in source.lower():
        sys.exit("blinding leak in %s: found %r" % (src_path, marker))

body = body.replace("{NOTIFIER}", a.notifier)

if "{TEST}" in body:
    if not a.test:
        sys.exit("%s needs --test" % a.template)
    with open(a.test) as f:
        body = body.replace("{TEST}", "```cpp\n" + f.read().rstrip() + "\n```")
if "{OUTPUT}" in body:
    if not a.output:
        sys.exit("%s needs --output" % a.template)
    with open(a.output) as f:
        body = body.replace("{OUTPUT}", "```\n" + f.read().rstrip() + "\n```")

parts = [body.rstrip(), ""]

# the test-writing phases get the shared rules; 2a is reasoning only
if a.template.startswith(("2b", "2c")):
    with open(os.path.join(PROMPTS, "shared_test_rules.md")) as f:
        parts += [f.read().rstrip(), ""]

# always present the header under its real name, never the variant name
parts += ["## %s (%s)" % (a.notifier, os.path.basename(HEADERS[a.notifier])),
          "", "```cpp", source.rstrip(), "```"]

prompt = "\n".join(parts) + "\n"
sys.stdout.write(prompt)

if a.meta:
    with open(a.meta, "w") as f:
        json.dump({
            "template": a.template,
            "variant": a.variant,
            "notifier": a.notifier,
            "prompt_sha256": sha(prompt),
            "source_sha256": sha(source),
            "source_path": os.path.relpath(src_path, ROOT),
        }, f, indent=2)

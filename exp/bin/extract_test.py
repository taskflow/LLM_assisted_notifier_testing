#!/usr/bin/env python3
# Pulls the C++ test out of a model response.
#
# The prompt asks for exactly one fenced cpp block. Zero blocks or several is
# itself a result - it counts against Test Compilability - so this reports the
# count rather than guessing which block was meant.
#
# usage: extract_test.py <response.md> <out.cpp>
# exits 0 on a clean single block, 1 otherwise

import re
import sys

FENCE = re.compile(r"```(?:cpp|c\+\+|C\+\+)?\s*\n(.*?)```", re.DOTALL)

response, out = sys.argv[1], sys.argv[2]

with open(response) as f:
    text = f.read()

blocks = FENCE.findall(text)

# ignore fences that are obviously not the test (shell snippets, output dumps)
code = [b for b in blocks if "int main" in b]

if len(code) != 1:
    sys.stderr.write("%s: found %d code blocks with int main (%d fences total)\n"
                     % (response, len(code), len(blocks)))
    if not code:
        sys.exit(1)
    # several candidates: take the longest so the run can still be attempted,
    # but the caller should record this as a format failure
    code = [max(code, key=len)]
    with open(out, "w") as f:
        f.write(code[0])
    sys.exit(1)

with open(out, "w") as f:
    f.write(code[0])
print(out)

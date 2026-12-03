#!/usr/bin/env bash
# Verifies the model cannot tell a patched prompt from a clean one.
#
# Two checks per 2b prompt:
#   1. the variant id never appears as a standalone token
#   2. it differs from the same prompt built on clean source ONLY inside the
#      code fence - i.e. the instructions are byte-identical, and the only
#      giveaway is the mutation itself, which is the thing under test
set -e

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
GEN="$ROOT/exp/prompts/generated/2b"
fails=0

for f in "$GEN"/*.txt; do
  base=$(basename "$f" .txt)                 # e.g. A2_AtomicNotifier_2b_1
  variant=${base%%_*}
  rest=${base#*_}
  notifier=${rest%%_*}
  tpl=${rest#*_}

  # 1. standalone variant token anywhere in the prompt
  if grep -qE "(^|[^A-Za-z0-9_])${variant}([^A-Za-z0-9_]|$)" "$f"; then
    echo "LEAK: $base mentions '$variant'"
    fails=$((fails+1))
  fi

  # 2. prose must match the clean build of the same template exactly
  clean=$(mktemp)
  "$ROOT/exp/bin/make_prompt.py" "$tpl" CLEAN "$notifier" > "$clean"
  prose_a=$(sed '/^```cpp$/,$d' "$f")
  prose_b=$(sed '/^```cpp$/,$d' "$clean")
  if [ "$prose_a" != "$prose_b" ]; then
    echo "LEAK: $base instructions differ from the clean build"
    fails=$((fails+1))
  fi
  rm -f "$clean"
done

n=$(ls "$GEN"/*.txt | wc -l | tr -d ' ')
if [ "$fails" -eq 0 ]; then
  echo "blinding OK: $n prompts, no variant ids, instructions identical to clean"
else
  echo "$fails problem(s) across $n prompts"; exit 1
fi

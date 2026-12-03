#!/usr/bin/env bash
# Extracts and scores every collected Phase 2b test.
#
# Resumable: skips any test already present in results/tests.csv. Uses 5 reps /
# 15s rather than 10/30 because calibration showed detection is nearly always
# 5/5 or 0/5, and the hang variants otherwise dominate wall time.
#
# usage: ./eval_all.sh [reps] [timeout] [model]
#
# model defaults to claude for backwards compatibility. The label selects both
# the response tree it reads (exp/responses/<model>/) and the test-name prefix
# it writes, which is how score.py --by-model tells the arms apart.
set -e

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REPS="${1:-5}"
TIMEOUT="${2:-15}"
MODEL="${3:-claude}"

if [ ! -d "$ROOT/exp/responses/$MODEL" ]; then
  echo "no responses for model '$MODEL' in exp/responses/" >&2; exit 1
fi
OUT="$ROOT/exp/results/tests.csv"
done_n=0; skip=0; nocode=0

for resp in "$ROOT"/exp/responses/$MODEL/2b_*/*/*.md; do
  tpl=$(basename "$(dirname "$(dirname "$resp")")")     # 2b_1
  bucket=$(basename "$(dirname "$resp")")               # A2_AtomicNotifier
  sample=$(basename "$resp" .md)
  variant=${bucket%%_*}
  name="${MODEL}_${variant}_${tpl}_s${sample}"

  if [ -f "$OUT" ] && cut -d, -f1 "$OUT" | grep -qx "$name"; then
    skip=$((skip+1)); continue
  fi

  src="$ROOT/exp/tests/$name.cpp"
  if ! "$ROOT/exp/bin/extract_test.py" "$resp" "$src" >/dev/null 2>&1; then
    # zero or multiple code blocks - a Test Compilability failure, recorded
    if [ ! -s "$src" ]; then
      echo "$name,$variant,arm64,no-code-block,-,-,-,-,-" >> "$OUT"
      nocode=$((nocode+1)); continue
    fi
  fi

  "$ROOT/exp/bin/eval_test.sh" "$src" "$variant" "$REPS" "$TIMEOUT" > /dev/null 2>&1 || true
  done_n=$((done_n+1))

  if [ $((done_n % 10)) -eq 0 ]; then
    wedged=$(ps -Ao stat | grep -c '^UE' || true)
    echo "  ...$done_n evaluated (wedged processes: $wedged)"
    if [ "$wedged" -gt 120 ]; then
      echo "ABORT: $wedged unkillable processes - reboot before continuing" >&2
      exit 1
    fi
  fi
done

echo "[$MODEL] evaluated $done_n, skipped $skip already-scored, $nocode with no code block"

#!/usr/bin/env bash
# Scores one generated test: does it compile, does it catch the bug, and does
# it stay quiet on correct code.
#
# A test that fires on CLEAN is not a detector no matter what it does on the
# variant, so both runs always happen.
#
# usage: ./eval_test.sh <test.cpp> <variant> [reps] [timeout] [arch]
# appends one row to exp/results/tests.csv and prints it
set -e

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SRC="$1"
VARIANT="$2"
REPS="${3:-10}"
TIMEOUT="${4:-30}"
ARCH="${5:-arm64}"

OUT="$ROOT/exp/results/tests.csv"
mkdir -p "$ROOT/exp/build" "$ROOT/exp/results"
[ -f "$OUT" ] || echo "test,variant,arch,compiled,detected,outcomes,first_round,false_positive,clean_outcomes" > "$OUT"

name=$(basename "$SRC" .cpp)
bin="$ROOT/exp/build/t_${name}_${VARIANT}"
clean_bin="$ROOT/exp/build/t_${name}_CLEAN"

# --- compile against the variant -------------------------------------------
if ! "$ROOT/exp/bin/build.sh" "$VARIANT" "$SRC" "$bin" "$ARCH" > /tmp/build_$$.log 2>&1; then
  echo "$name,$VARIANT,$ARCH,no,-,-,-,-,-" >> "$OUT"
  echo "$name  COMPILE FAILED"
  sed -n '1,5p' /tmp/build_$$.log
  rm -f /tmp/build_$$.log
  exit 0
fi
rm -f /tmp/build_$$.log

run_and_summarise() {   # $1 = binary -> sets OUTCOMES, HITS, ROUND
  local rows
  set +e
  rows=$("$ROOT/exp/bin/run.py" "$REPS" "$TIMEOUT" "$1" 2>/dev/null | tail -n +2)
  set -e
  OUTCOMES=$(echo "$rows" | cut -d, -f2 | sort -u | paste -sd/ -)
  HITS=$(echo "$rows" | awk -F, '$2!="pass"' | wc -l | tr -d ' ')
  ROUND=$(echo "$rows" | awk -F, '$2!="pass" && $5!="" {print $5; exit}')
}

# --- does it catch the bug --------------------------------------------------
run_and_summarise "$bin"
detected="$HITS/$REPS"
outcomes="$OUTCOMES"
first_round="${ROUND:--}"

# --- does it stay quiet on correct code -------------------------------------
"$ROOT/exp/bin/build.sh" CLEAN "$SRC" "$clean_bin" "$ARCH" > /dev/null 2>&1
run_and_summarise "$clean_bin"
false_positive="$HITS/$REPS"
clean_outcomes="$OUTCOMES"

row="$name,$VARIANT,$ARCH,yes,$detected,$outcomes,$first_round,$false_positive,$clean_outcomes"
echo "$row" >> "$OUT"
echo "$row"

#!/usr/bin/env bash
# Phase 1 sanity check / detectability calibration.
#
# Builds taskflow's own notifier test suite against every variant and runs a
# subset of it. This is what tells us (a) that each injected bug is actually
# live, and (b) how hard it is to see, which is the Easy/Medium/Hard column in
# the design doc. Any variant that passes here is either a control (A3) or a
# bug the reference suite cannot see, and no LLM-written test is likely to do
# better.
#
# usage: ./calibrate.sh [arch] [reps]     (default: arm64, 5 reps)
#
# env overrides:
#   CASES     doctest -tc filter (default: the quick subset below)
#   VARIANTS  which variants to run
#   TIMEOUT   seconds before a run counts as a hang
#   TAG       suffix for the output file, so a deep pass doesn't overwrite
set -e

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ARCH="${1:-arm64}"
REPS="${2:-5}"
TIMEOUT="${TIMEOUT:-15}"
TAG="${TAG:-}"

# 8-thread cases plus one case per mechanism - covers notify_one / notify_n /
# notify_all / cancel_wait / the prepare-commit window, and runs in under a
# second on a clean build
CASES="${CASES:-*.8threads,*Basic,*notify_before_commit.8threads,*notify_n_releases_committed.N8*,*rapid_cancel_integrity.1k_cycles,*notify_one_at_prewaiter_window.50rounds,*notify_n_zero_is_noop.8threads}"

VARIANTS="${VARIANTS:-CLEAN A1 A2 A3 A4 A5 N1 N2 N3 N4 N4b N5}"
OUT="$ROOT/exp/results/calibration_${ARCH}${TAG}.csv"

mkdir -p "$ROOT/exp/build" "$ROOT/exp/results"
echo "variant,arch,rep,outcome,seconds,exit_code,last_round" > "$OUT"

for v in $VARIANTS; do
  bin="$ROOT/exp/build/ref_${v}_${ARCH}"
  "$ROOT/exp/bin/build.sh" "$v" "$ROOT/taskflow/unittests/test_notifiers.cpp" "$bin" "$ARCH"

  # run.py exits 1 when the bug showed up, which is the good outcome here
  set +e
  "$ROOT/exp/bin/run.py" "$REPS" "$TIMEOUT" "$bin" -tc="$CASES" \
    | tail -n +2 | sed "s/^/$v,$ARCH,/" >> "$OUT"
  set -e

  # summarise: how many of the reps caught something
  hits=$(tail -n +2 "$OUT" | awk -F, -v v="$v" '$1==v && $4!="pass"' | wc -l | tr -d ' ')
  modes=$(tail -n +2 "$OUT" | awk -F, -v v="$v" '$1==v && $4!="pass" {print $4}' | sort -u | paste -sd/ -)
  printf "%-5s %s/%s reps detected %s\n" "$v" "$hits" "$REPS" "${modes:--}"
done

echo
echo "wrote $OUT"

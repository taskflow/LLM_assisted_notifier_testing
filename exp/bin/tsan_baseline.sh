#!/usr/bin/env bash
# ThreadSanitizer baseline (design doc "Experimental Controls" #2).
#
# Builds taskflow's notifier suite with -fsanitize=thread against every variant
# and records what TSan reports. Expect it to catch very little: A1, A5 and N1
# downgrade fences on operations that stay std::atomic, and relaxed atomics are
# not data races under the C++ model, so TSan is not designed to flag them.
# The near-zero result is the point of the control, not a setup failure.
#
# TSAN_OPTIONS log_path makes TSan write reports to its own files, so we get
# them even when the run is killed on timeout.
#
# usage: ./tsan_baseline.sh [reps] [timeout]    (default 2 reps, 30s)
set -e

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REPS="${1:-2}"
TIMEOUT="${2:-30}"

CASES='*.8threads,*Basic,*notify_before_commit.8threads,*notify_n_releases_committed.N8*,*rapid_cancel_integrity.1k_cycles,*notify_one_at_prewaiter_window.50rounds,*notify_n_zero_is_noop.8threads'
VARIANTS="${VARIANTS:-CLEAN A1 A2 A3 A4 A5 N1 N2 N3 N4 N4b N5}"

LOGDIR="$ROOT/exp/results/tsan"
OUT="$ROOT/exp/results/tsan.csv"
rm -rf "$LOGDIR"; mkdir -p "$LOGDIR" "$ROOT/exp/build"
echo "variant,warnings,kinds,outcomes" > "$OUT"

for v in $VARIANTS; do
  bin="$ROOT/exp/build/tsan_$v"
  "$ROOT/exp/bin/build.sh" "$v" "$ROOT/taskflow/unittests/test_notifiers.cpp" "$bin" arm64 tsan

  export TSAN_OPTIONS="halt_on_error=0:second_deadlock_stack=1:log_path=$LOGDIR/$v"
  set +e
  outcomes=$("$ROOT/exp/bin/run.py" "$REPS" "$TIMEOUT" "$bin" -tc="$CASES" 2>/dev/null \
             | tail -n +2 | cut -d, -f2 | sort -u | paste -sd/ -)
  set -e
  unset TSAN_OPTIONS

  # TSan writes one file per pid; count the reports across all of them
  warns=$(cat "$LOGDIR/$v".* 2>/dev/null | grep -c "^WARNING: ThreadSanitizer" || true)
  kinds=$(cat "$LOGDIR/$v".* 2>/dev/null \
          | sed -n 's/^WARNING: ThreadSanitizer: \([a-z ]*\).*/\1/p' \
          | sort -u | paste -sd';' - || true)

  echo "$v,$warns,${kinds:--},${outcomes:--}" >> "$OUT"
  printf "%-5s %2s warnings  %-28s %s\n" "$v" "$warns" "${kinds:--}" "${outcomes:--}"
done

echo
echo "wrote $OUT (raw reports in $LOGDIR)"

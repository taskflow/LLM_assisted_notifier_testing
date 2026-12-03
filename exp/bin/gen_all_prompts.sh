#!/usr/bin/env bash
# Generates every Phase 2a and 2b prompt and the manifest of planned runs.
#
# Prompts are deterministic, so this can be re-run at any time; the manifest is
# what the driver walks. Samples are repeated calls with the same prompt, so
# only one prompt file exists per (template, variant).
#
# usage: ./gen_all_prompts.sh [samples]     (default 5)
set -e

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SAMPLES="${1:-5}"
OUTDIR="$ROOT/exp/prompts/generated"
MANIFEST="$ROOT/exp/results/manifest.csv"

# variant -> which notifier its header belongs to
ATOMIC="A1 A2 A3 A4 A5"
NONBLOCKING="N1 N2 N3 N4 N4b N5"

models=$(grep -v '^\s*#' "$ROOT/exp/models.txt" | awk 'NF{print $1}')
if [ -z "$models" ]; then
  echo "note: no models configured in exp/models.txt yet."
  echo "      prompts will still be generated; the manifest will list them as TBD."
  models="TBD"
fi

rm -rf "$OUTDIR"; mkdir -p "$OUTDIR/2a" "$OUTDIR/2b" "$ROOT/exp/results"
echo "phase,template,variant,notifier,prompt,model,sample,response,status" > "$MANIFEST"

emit() {   # $1 phase  $2 template  $3 variant  $4 notifier
  local phase="$1" tpl="$2" variant="$3" notifier="$4"
  local stem="${variant}_${notifier}_${tpl}"
  local prompt="$OUTDIR/$phase/$stem.txt"
  "$ROOT/exp/bin/make_prompt.py" "$tpl" "$variant" "$notifier" \
      --meta "$OUTDIR/$phase/$stem.json" > "$prompt"
  for m in $models; do
    for s in $(seq 1 "$SAMPLES"); do
      local resp="exp/responses/$m/$tpl/${variant}_${notifier}/$s.md"
      echo "$phase,$tpl,$variant,$notifier,${prompt#$ROOT/},$m,$s,$resp,pending" >> "$MANIFEST"
    done
  done
}

# --- 2a: reasoning on clean source, once per notifier ------------------------
for tpl in 2a_1 2a_2 2a_3 2a_4; do
  emit 2a "$tpl" CLEAN AtomicNotifier
  emit 2a "$tpl" CLEAN NonblockingNotifier
done

# --- 2b: test generation, one bug at a time ---------------------------------
for tpl in 2b_1 2b_2 2b_3; do
  for v in $ATOMIC;      do emit 2b "$tpl" "$v" AtomicNotifier;      done
  for v in $NONBLOCKING; do emit 2b "$tpl" "$v" NonblockingNotifier; done
done

echo "prompts:  $(find "$OUTDIR" -name '*.txt' | wc -l | tr -d ' ')"
echo "planned runs: $(( $(wc -l < "$MANIFEST") - 1 ))  (samples=$SAMPLES, models: $models)"
echo "manifest: ${MANIFEST#$ROOT/}"

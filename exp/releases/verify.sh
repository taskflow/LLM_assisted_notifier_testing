#!/usr/bin/env bash
# Serial re-check of screen hits: 10 reps each on the release and on CLEAN.
cd "$(dirname "$0")/../.."
out=exp/results/releases_verify.csv
echo "test,build,rep,outcome,seconds,exit_code,last_round" > $out
for t in claude_N2_2b_2_s4 claude_N3_2b_2_s3 claude_N4_2b_2_s3; do
  exp/bin/build.sh CLEAN exp/tests/$t.cpp exp/build/rel/${t}__CLEAN >/dev/null 2>&1
  for v in REL_v3110_NBV2 REL_v390_NBV2 CLEAN; do
    exp/bin/run.py 10 30 exp/build/rel/${t}__$v 2>/dev/null | tail -n +2 | sed "s/^/$t,$v,/" >> $out
  done
done
echo done

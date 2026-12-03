#!/usr/bin/env bash
# Builds a variant include tree in exp/variants/<bug>/.
# usage: ./mutate.sh CLEAN A1 A2 ...
set -e

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"

for bug in "$@"; do
  out="$ROOT/exp/variants/$bug"

  rm -rf "$out"
  mkdir -p "$out"
  cp -R "$ROOT/taskflow/taskflow" "$out/taskflow"
  cp -R "$ROOT/taskflow/3rd-party" "$out/3rd-party"

  if [ "$bug" != "CLEAN" ]; then
    patch -p1 -s -d "$out" < "$ROOT/exp/bugs/$bug.patch"
  fi

  # the LLM must not be able to tell a patched file from a clean one,
  # so stop if a marker comment somehow ended up in there
  if grep -rniE 'inject|mutation' "$out/taskflow/core/atomic_notifier.hpp" \
                                  "$out/taskflow/core/nonblocking_notifier.hpp"; then
    echo "$bug: marker comment left in the source, fix the patch" >&2
    exit 1
  fi

  echo "$bug"
done

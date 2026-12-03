#!/usr/bin/env bash
# Compiles a test against one variant.
# usage: ./build.sh <variant> <test.cpp> <output> [arm64|x86_64] [tsan]
set -e

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
variant="$1"
src="$2"
out="$3"
arch="${4:-arm64}"
san="${5:-none}"

inc="$ROOT/exp/variants/$variant"
if [ ! -d "$inc" ]; then
  echo "run mutate.sh $variant first" >&2
  exit 1
fi

# no -DNDEBUG: A4, N4b and N5 show up as assert() failures in the destructors,
# so assertions have to stay on. this is also why we don't use taskflow's
# cmake Release build, which defines NDEBUG.
flags="-std=c++20 -g -pthread -arch $arch -I$inc -I$inc/3rd-party/doctest"

if [ "$san" = "tsan" ]; then
  flags="$flags -fsanitize=thread -O1"
else
  flags="$flags -O2"
fi

c++ $flags "$src" -o "$out"

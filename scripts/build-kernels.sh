#!/bin/sh
# Rebuilds src/ml/kernels.wasm.ts from kernels.c. Needs clang with the wasm32 target and wasm-ld.
set -e
cd "$(dirname "$0")/../src/ml"
out=$(mktemp)
clang --target=wasm32 -O3 -ffast-math -fno-math-errno -msimd128 -mbulk-memory -nostdlib -fvisibility=hidden \
  -Wl,--no-entry -Wl,--export-dynamic -Wl,--import-memory -Wl,--strip-all -o "$out" kernels.c
{
  echo "// Built from kernels.c by scripts/build-kernels.sh. Do not edit."
  printf "export const KERNELS = '%s';\n" "$(base64 < "$out" | tr -d '\n')"
} > kernels.wasm.ts
wc -c "$out"
rm "$out"

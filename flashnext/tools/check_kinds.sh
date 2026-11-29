#!/bin/bash
# check_kinds.sh <dir of llama.cpp's libraries> <shard>...: every tensor of the model decoded by fnref and by
# llama.cpp's own library, each summed up; the two lists compared line by line.
# Leaves fnref.sums and ggml.sums in $OUT (default: the current directory).
set -eu
L=$1; shift
HERE=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-.}; J=${J:-10}
clang -O2 -o "$HERE/target/ggml_hash" "$HERE/tools/ggml_hash.c" "$L/libggml-base.0.dylib" -Wl,-rpath,"$L" -lpthread
"$HERE/target/release/fnref" list "$@" > "$OUT/tensors.tsv"
/usr/bin/time -p "$HERE/target/release/fnref" hashes "$@" -j "$J" | cut -f1,3,4 > "$OUT/fnref.sums"
/usr/bin/time -p "$HERE/target/ggml_hash" "$J" < "$OUT/tensors.tsv" | cut -f1,3,4 > "$OUT/ggml.sums"
echo "tensors: $(wc -l < "$OUT/fnref.sums" | tr -d ' ') by fnref, $(wc -l < "$OUT/ggml.sums" | tr -d ' ') by the library"
# by kind: tensors, values, how many differ
paste "$OUT/tensors.tsv" "$OUT/fnref.sums" "$OUT/ggml.sums" | awk -F'\t' '{k=$3; n[k]++; v[k]+=$4; if ($10 != $13 || $8 != $11) d[k]++} END{for (k in n) printf "kind %2d: %4d tensors, %14d values, %d differ\n", k, n[k], v[k], d[k]+0}' | sort -k2 -n
cmp -s "$OUT/fnref.sums" "$OUT/ggml.sums" && echo "ALL THE SAME" || { echo "DIFFERENT:"; diff "$OUT/fnref.sums" "$OUT/ggml.sums" | head -20; }

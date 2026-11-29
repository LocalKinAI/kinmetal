#!/bin/bash
# dump_ref.sh <dir of llama.cpp's libraries> <headers> <first shard> <out dir>: the two reference runs
# (a short prompt with every named tensor, one of about sixty tokens with what a layer hands on).
# Maps the whole model, on the processor only: on a shared machine, run it when nothing else holds a model.
set -eu
L=$1; INC=$2; M=$3; OUT=$4
HERE=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$HERE/target" "$OUT"
clang -O2 -I "$INC" -o "$HERE/target/llama_dump" "$HERE/tools/llama_dump.c" "$L/libllama.0.dylib" "$L/libggml.0.dylib" "$L/libggml-base.0.dylib" -Wl,-rpath,"$L"
SHORT='The capital of France is'
LONG='Hyper-connections keep four parallel residual streams instead of one. 北京是中国的首都，上海是最大的城市。 def add(a, b):
    return a + b
Q: What is 17 + 25? A: 42. The quick brown fox jumps over the lazy dog, and then'
/usr/bin/time -l "$HERE/target/llama_dump" "$M" "$OUT/short" all "${J:-10}" "$SHORT" 2> "$OUT/short.err" || { tail -5 "$OUT/short.err"; exit 1; }
grep -E "maximum resident|real" "$OUT/short.err" | tr -s ' '
/usr/bin/time -l "$HERE/target/llama_dump" "$M" "$OUT/long" main "${J:-10}" "$LONG" 2> "$OUT/long.err" || { tail -5 "$OUT/long.err"; exit 1; }
grep -E "maximum resident|real" "$OUT/long.err" | tr -s ' '
# the 65 tokens again with every named tensor (4.7 GB): what `fnref whole` is fed stage by stage
"$HERE/target/llama_dump" "$M" "$OUT/long-all" all "${J:-10}" "@$OUT/long/tokens.txt" 2> "$OUT/long-all.err" || { tail -5 "$OUT/long-all.err"; exit 1; }

#!/bin/bash
# picks_run.sh <out folder>: the traces of picks, one run at a time, on the laptop (the lock taken for each).
# Maps the whole model on the processor: nothing may be loaded in kinfer or Ollama.
set -u
HERE=$(cd "$(dirname "$0")/.." && pwd); OUT=${1:-$HOME/kinfer-bench/fn-gpu/picks}; mkdir -p "$OUT" "$HERE/target"
LIB=$HOME/Library/Caches/kinfer/lib/darwin_arm64_b11998k10; INC=$HOME/kinfer-bench/fn-ref/include
M=$HOME/.kinfer/models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
LOCK=$HOME/kinfer-bench/laptop.lock
clang -O2 -I "$INC" -o "$HERE/target/picks_dump" "$HERE/tools/picks_dump.c" "$LIB/libllama.0.dylib" "$LIB/libggml.0.dylib" "$LIB/libggml-base.0.dylib" -Wl,-rpath,"$LIB" || exit 1
for run in ${RUNS:-check65 zh py agent}; do
  for i in $(seq 1 360); do [ -f "$LOCK" ] || break; sleep 5; done
  [ -f "$LOCK" ] && { echo "$run: the laptop is taken ($(cat "$LOCK")): not run"; continue; }
  n=$(curl -s -m 4 127.0.0.1:11500/api/ps | grep -c '"name"'); o=$(curl -s -m 4 127.0.0.1:11434/api/ps | grep -c '"name"')
  [ "$n" = "0" ] && [ "$o" = "0" ] || { echo "$run: a model is loaded on the laptop: not run"; continue; }
  echo "fork2 $(date +%H:%M:%S) llama.cpp writing a reply on the processor, for its picks ($run)" > "$LOCK"
  want=300; [ "$run" = "check65" ] && want=0
  echo "== $run $(date +%H:%M:%S)"
  KEEP=""; [ "$run" = "check65" ] || KEEP=END_NEWLINE=1
  env $KEEP VOCAB=1 /usr/bin/time -l "$HERE/target/picks_dump" "$M" "$OUT/$run" "${J:-12}" $want "$HERE/tools/prompts/$run.txt" 2> "$OUT/$run.err" || tail -4 "$OUT/$run.err"
  rm -f "$LOCK"
  grep -E " real |maximum resident|peak memory" "$OUT/$run.err" | tr -s ' ' | tr '\n' ';'; echo
done

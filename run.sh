#!/bin/sh
# build the kernel and start it in the emulator with a model in its memory (the serial line is this
# terminal; /off switches it off). Its port 80 is this computer's 127.0.0.1:PORT (default 11599).   usage: run.sh [seconds before it is stopped, default 120] [model.gguf]
cd "$(dirname "$0")" || exit 1
export PATH="/opt/homebrew/bin:$HOME/.cargo/bin:$PATH"
LIMIT="${1:-120}"; MODEL="${2:-models/SmolLM2-135M-Instruct-Q8_0.gguf}"
cargo build -q -p kinfer-bare --target aarch64-unknown-none --release ${FEATURES:+--features $FEATURES} || exit 1
K=target/aarch64-unknown-none/release/kinfer-bare
# stopped after LIMIT seconds if it is still this emulator (it takes this script's own process number)
( sleep "$LIMIT"; ps -p $$ -o comm= | grep -q qemu && kill -9 $$ ) > /dev/null 2>&1 < /dev/null &
exec qemu-system-aarch64 -machine virt -accel hvf -cpu host -smp ${CORES:-1} -m 4G \
    -display none -serial stdio -monitor none -kernel "$K" -device loader,file="$MODEL",addr=0x80000000,force-raw=on \
    -global virtio-mmio.force-legacy=false -netdev user,id=n0,hostfwd=tcp:127.0.0.1:${PORT:-11599}-:80 -device virtio-net-device,netdev=n0

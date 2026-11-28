#!/bin/bash
# pictop_cpu.sh name pictures question: llama.cpp with the language model on the processor
export PATH="/opt/homebrew/bin:$PATH"
cd ~/kinfer-bench/conc
export PICTOP_MODEL=$HOME/.kinfer/models/ornith-1.5-35b.gguf
export PICTOP_PROJ=$(ls $HOME/.ollama/models/blobs/sha256-d9ce31026d1c*)
t=$(date +%s)
PICTOP_CPU=1 PICTOP_MODE=llama PICTOP_PIC="$2" PICTOP_Q="$3" ./pictop.test -test.run PicTop -test.v -test.timeout 60m > pictop-$1-cpu.log 2>&1
echo "== $1 (processor, $(( $(date +%s) - t )) s) | llama on the graphics processor | kinMetal"
paste <(grep -h "TOP" pictop-$1-cpu.log | sed 's/.*TOP//' | head -6) <(grep -h "TOP" pictop-$1-llama.log | sed 's/.*TOP//' | head -6) <(grep -h "TOP" pictop-$1-metal.log | sed 's/.*TOP//' | head -6)

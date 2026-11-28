#!/bin/bash
# pictop.sh: what may follow a prompt with a picture, llama.cpp against kinMetal
export PATH="/opt/homebrew/bin:$PATH"
cd ~/kinfer-bench/conc
export PICTOP_MODEL=$HOME/.kinfer/models/ornith-1.5-35b.gguf
export PICTOP_PROJ=$(ls $HOME/.ollama/models/blobs/sha256-d9ce31026d1c*)
export KINFER_METAL_BIN=$HOME/kinfer-bare/target/release/kinmetal
I=$HOME/kinfer-bench/inkling/pics; V=$HOME/kinfer-bench/v071/media
W="Describe this picture in detail: say what is at the top, at the bottom, on the left and on the right."
one() { # name pictures question
  for mode in llama metal; do
    PICTOP_MODE=$mode PICTOP_PIC="$2" PICTOP_Q="$3" ./pictop.test -test.run PicTop -test.v > pictop-$1-$mode.log 2>&1
  done
  echo "== $1: $(grep -h 'cells asked' pictop-$1-llama.log pictop-$1-metal.log | tr '\n' ' ')"
  paste <(grep -h "TOP" pictop-$1-llama.log | sed 's/.*TOP//' | head -6) <(grep -h "TOP" pictop-$1-metal.log | sed 's/.*TOP//' | head -6)
}
if [ -n "$1" ]; then one "$@"; exit; fi
one shapes $I/shapes.png "List every shape in this picture with its colour and where it is (left, right, top, bottom, middle)."
one text $I/text.png "Read out every word written in this picture, exactly as written, line by line."
one tall $V/tall.png "$W"
one wide $V/wide.jpg "$W"
one cam $I/cam8615.jpg "$W"
one two $I/shapes.png,$I/text.png "Here are two pictures. What is in the first, and what is in the second? How do they differ?"

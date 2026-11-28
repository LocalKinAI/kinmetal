#!/bin/bash
# the whole check set against the engine kept loaded on 11598 (started and stopped here)
export PATH="/opt/homebrew/bin:$PATH"
O=~/kinfer-bench/conc; T=${1:-a}
M=~/.kinfer/models/ornith-1.5-35b.gguf
PY=/opt/homebrew/bin/python3.13
cd ~/kinfer-bare
./target/release/kgpu $M serve 11598 > $O/serve-$T.log 2>&1 < /dev/null &
SP=$!; echo $SP > $O/serve.pid
for i in $(seq 1 60); do curl -s -m 2 127.0.0.1:11598/api/version > /dev/null && break; sleep 1; done
{
echo "##### replies"; $PY /tmp/replies_ours.py $O/replies-$T.json
echo "##### fresh ours"; $PY /tmp/fresh_read.py ours
echo "##### fresh kinfer"; $PY /tmp/fresh_read.py kinfer
echo "##### fresh ours again"; $PY /tmp/fresh_read.py ours
echo "##### longq"; $PY /tmp/longq.py http://127.0.0.1:11598 $O/longq-$T.json
echo "##### together"; $PY /tmp/together_check.py
echo "##### marks"; $PY /tmp/marks_check.py
echo "##### tools"; $PY check/tools.py
for k in write prompt first four; do echo "##### $k"; ONLY="kept loaded,with its" $PY check/compare.py $k; done
echo "##### after a rest"; $PY /tmp/idle_read.py ours kinfer ours
} > $O/out-$T.txt 2>&1
kill $SP
sleep 3
{ echo "##### after a rest, ollama (ours stopped)"; $PY /tmp/idle_read.py ollama kinfer; } >> $O/out-$T.txt 2>&1
echo done > $O/done-$T

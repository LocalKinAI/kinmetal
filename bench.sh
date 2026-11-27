#!/bin/sh
# bench.sh <tree> <cores> <label> [asks]   (MODEL=<gguf> for another model, WAIT=<seconds> before the first ask): start that tree's machine on port 11597, ask for 200 tokens a few times, stop it
P="Write a long story about a lighthouse keeper and the sea."
ask() { curl -s -m 80 http://127.0.0.1:11597/api/chat -d '{"model":"smollm2:135m","stream":false,"messages":[{"role":"user","content":"'"$P"'"}],"options":{"temperature":0,"num_predict":200}}' | python3 -c 'import sys,json; d=json.load(sys.stdin); print("%.0f" % (d["eval_count"]/d["eval_duration"]*1e9), end=" ")'; }
( sleep 90 ) | ( cd $1 && CORES=$2 PORT=11597 ./run.sh 95 ${MODEL:+"$MODEL"} ) > /tmp/kb-vm.log 2>&1 &
sleep ${WAIT:-4}
printf "   %-44s " "$3"
i=0; while [ $i -lt ${4:-4} ]; do ask; i=$((i+1)); done
grep -o "ready [0-9.]* s" /tmp/kb-vm.log | head -1
pkill -f "hostfwd=tcp:127.0.0.1:11597"; sleep 1.5

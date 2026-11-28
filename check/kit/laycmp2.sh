#!/bin/bash
# laycmp2.sh: for each layout of a picture's cells, how far kinMetal is from llama.cpp reading the cells at the very same positions
export PATH="/opt/homebrew/bin:$PATH"
cd ~/kinfer-bench/conc
export PICTOP_MODEL=$HOME/.kinfer/models/ornith-1.5-35b.gguf PICTOP_PROJ=$(ls $HOME/.ollama/models/blobs/sha256-d9ce31026d1c*) KINFER_METAL_BIN=$HOME/kinfer-bare/target/release/kinmetal
I=$HOME/kinfer-bench/inkling/pics; V=$HOME/kinfer-bench/v071/media
LAYS="${LAYS:-default line swap}"
n=0
while IFS='|' read -r pic q; do
  n=$((n+1))
  for lay in $LAYS; do
    PICTOP_LLAMA_LAY=$lay PICTOP_MODE=llama PICTOP_PIC="$pic" PICTOP_Q="$q" ./pictop.test -test.run PicTop -test.v 2>&1 | grep TOP > l2-$n-$lay-llama.top
    KGPU_LAY=$lay PICTOP_MODE=metal PICTOP_PIC="$pic" PICTOP_Q="$q" ./pictop.test -test.run PicTop -test.v 2>&1 | grep TOP | sed 's/.*TOP/TOP/' > l2-$n-$lay-metal.top
  done
done <<Q
$I/cam8615.jpg|Describe this picture in detail: say what is at the top, at the bottom, on the left and on the right.
$I/cam8715.jpg|Describe what is in the top half of this picture, then the bottom half.
$I/shapes.png|Which shape is in the top left corner, and which is in the bottom right corner?
$V/wide.jpg|What is at the far left edge of this picture, and what is at the far right edge?
$I/odd.png|Where in this picture is the bright spot: top, bottom, left or right?
$I/alpha.png|What is written or drawn in this picture, and where?
Q
/opt/homebrew/bin/python3.13 - "$LAYS" $n <<'PY'
import sys, math, re
lays=sys.argv[1].split(); n=int(sys.argv[2])
def top(f):
    d={}
    for l in open(f):
        m=re.search(r'TOP\s+(\d+)\s+([0-9.]+)', l)
        if m: d[int(m.group(1))]=float(m.group(2))
    return d
tot={l:0 for l in lays}
for i in range(1,n+1):
    row=[]
    for l in lays:
        a=top('l2-%d-%s-llama.top'%(i,l)); b=top('l2-%d-%s-metal.top'%(i,l)); ks=set(a)|set(b)
        kl=sum((a.get(k,1e-4)-b.get(k,1e-4))*math.log(a.get(k,1e-4)/b.get(k,1e-4)) for k in ks)
        tot[l]+=kl; t=max(a,key=a.get)
        row.append('%s %.4f (top %.3f|%.3f)' % (l, kl, a[t], b.get(t,0)))
    print(i, ' | '.join(row))
print('sum', {l: round(v,4) for l,v in tot.items()})
PY

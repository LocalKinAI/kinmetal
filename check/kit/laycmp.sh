#!/bin/bash
# laycmp.sh: how far kinMetal's next-token distribution is from llama.cpp's after a picture, for several layouts of the picture's cells
export PATH="/opt/homebrew/bin:$PATH"
cd ~/kinfer-bench/conc
export PICTOP_MODEL=$HOME/.kinfer/models/ornith-1.5-35b.gguf PICTOP_PROJ=$(ls $HOME/.ollama/models/blobs/sha256-d9ce31026d1c*) KINFER_METAL_BIN=$HOME/kinfer-bare/target/release/kinmetal
I=$HOME/kinfer-bench/inkling/pics; V=$HOME/kinfer-bench/v071/media
LAYS="${LAYS:-default swap line}"
n=0
while IFS='|' read -r pic q; do
  n=$((n+1))
  PICTOP_MODE=llama PICTOP_PIC="$pic" PICTOP_Q="$q" ./pictop.test -test.run PicTop -test.v 2>&1 | grep TOP > lay-$n-llama.top
  for lay in $LAYS; do
    KGPU_LAY=$lay PICTOP_MODE=metal PICTOP_PIC="$pic" PICTOP_Q="$q" ./pictop.test -test.run PicTop -test.v 2>&1 | grep TOP | sed 's/.*TOP/TOP/' > lay-$n-$lay.top
  done
done <<Q
$I/cam8615.jpg|Is this picture taken indoors or outdoors? Answer with one word.
$I/cam8615.jpg|What is in the bottom left corner of this picture?
$I/cam8715.jpg|Describe what is in the top half of this picture, then the bottom half.
$I/shapes.png|Which shape is in the top left corner, and which is in the bottom right corner?
$I/shapes.png|Going left to right along the top row, name the shapes.
$V/tall.png|What colour is the largest circle near the top of this picture?
$V/wide.jpg|What is at the far left edge of this picture, and what is at the far right edge?
$I/big.jpg|Name the colour of each quarter of this picture: top left, top right, bottom left, bottom right.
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
    a=top('lay-%d-llama.top'%i); row=[]
    for l in lays:
        b=top('lay-%d-%s.top'%(i,l)); ks=set(a)|set(b)
        kl=sum((a.get(k,1e-4)-b.get(k,1e-4))*math.log(a.get(k,1e-4)/b.get(k,1e-4)) for k in ks)
        tot[l]+=kl; t=max(a,key=a.get)
        row.append('%s %.4f (top %.3f|%.3f)' % (l, kl, a[t], b.get(t,0)))
    print(i, ' | '.join(row))
print('sum', {l: round(v,4) for l,v in tot.items()})
PY

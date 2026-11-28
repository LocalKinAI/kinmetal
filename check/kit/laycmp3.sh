#!/bin/bash
# laycmp3.sh: llama.cpp on the processor for the ten questions of laycmp.sh, then every engine against every other
export PATH="/opt/homebrew/bin:$PATH"
cd ~/kinfer-bench/conc
export PICTOP_MODEL=$HOME/.kinfer/models/ornith-1.5-35b.gguf PICTOP_PROJ=$(ls $HOME/.ollama/models/blobs/sha256-d9ce31026d1c*)
I=$HOME/kinfer-bench/inkling/pics; V=$HOME/kinfer-bench/v071/media
n=0
while IFS='|' read -r pic q; do
  n=$((n+1))
  [ -s lay-$n-cpu.top ] || PICTOP_CPU=1 PICTOP_MODE=llama PICTOP_PIC="$pic" PICTOP_Q="$q" ./pictop.test -test.run PicTop -test.v -test.timeout 60m 2>&1 | grep TOP > lay-$n-cpu.top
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
/opt/homebrew/bin/python3.13 - $n <<'PY'
import sys, math, re, os
n=int(sys.argv[1])
def top(f):
    d={}
    if not os.path.exists(f): return d
    for l in open(f):
        m=re.search(r'TOP\s+(\d+)\s+([0-9.]+)', l)
        if m: d[int(m.group(1))]=float(m.group(2))
    return d
def kl(a,b):
    ks=set(a)|set(b)
    return sum((a.get(k,1e-4)-b.get(k,1e-4))*math.log(a.get(k,1e-4)/b.get(k,1e-4)) for k in ks)
names=['cpu','llama','default','swap','line','zero','tlast']
pairs=[('cpu','llama'),('cpu','default'),('llama','default'),('cpu','swap'),('cpu','line'),('cpu','zero'),('cpu','tlast')]
tot={p:0 for p in pairs}
print('    '+'  '.join('%s~%s'%p for p in pairs))
for i in range(1,n+1):
    t={k:top('lay-%d-%s.top'%(i,k)) for k in names}
    row=[]
    for p in pairs:
        if t[p[0]] and t[p[1]]:
            v=kl(t[p[0]],t[p[1]]); tot[p]+=v; row.append('%.3f'%v)
        else: row.append('  -  ')
    print('%2d  '%i+'        '.join(row))
print('sum '+'        '.join('%.3f'%tot[p] for p in pairs))
PY

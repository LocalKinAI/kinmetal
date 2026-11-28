#!/bin/bash
# mixed_only.sh BINARY: the one saved reply that sits on a close call, against the saved words
export PATH="/opt/homebrew/bin:$PATH"
M=~/.kinfer/models/ornith-1.5-35b.gguf
n=$(curl -s -m 3 127.0.0.1:11434/api/ps | grep -c ornith); [ "$n" != "0" ] && { echo "ollama holds ornith: not started"; exit 1; }
$1 $M serve 11598 > /tmp/mixed_only.log 2>&1 < /dev/null &
SP=$!
for i in $(seq 1 90); do curl -s -m 2 127.0.0.1:11598/api/version > /dev/null && break; sleep 1; done
/opt/homebrew/bin/python3.13 - <<'PY'
import json, urllib.request, os
Q={"mixed":"First explain in three paragraphs of plain prose why caching speeds programs up. Then write a complete Python class implementing an LRU cache with type hints and docstrings, and after it a Go version of the same.",
   "story":"Write a long story about a lighthouse keeper and the sea."}
saved=json.load(open(os.path.expanduser("~/kinfer-bench/half16/replies-direct.json")))
for k,q in Q.items():
    body={"model":"ornith-1.5:35b","stream":False,"think":False,"messages":[{"role":"user","content":q}],"options":{"temperature":0,"num_predict":500,"seed":1}}
    d=json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11598/api/chat",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=900).read())
    t=d["message"]["content"]; s=saved[k]; s=s if isinstance(s,str) else s.get("text")
    n=next((i for i,(p,q2) in enumerate(zip(t,s)) if p!=q2), min(len(t),len(s)))
    print(k, "SAME" if t==s else "parts after %d chars" % n, "%.1f tok/s" % (d["eval_count"]/d["eval_duration"]*1e9))
PY
kill $SP; wait $SP 2>/dev/null

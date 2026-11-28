#!/usr/bin/env python3
# flex_test.py: the engine by itself (port 11598): a question too long for a seat, the answers against fixed long seats, and the way back
import json, urllib.request, sys, time, threading, os
U="http://127.0.0.1:11598"
def chat(q, n=60):
    b={"model":"x","stream":False,"think":False,"messages":[{"role":"user","content":q}],"options":{"temperature":0,"num_predict":n}}
    t=time.time()
    try: d=json.loads(urllib.request.urlopen(urllib.request.Request(U+"/api/chat", json.dumps(b).encode(), {"Content-Type":"application/json"}), timeout=900).read())
    except urllib.error.HTTPError as e: return {"error": e.read()[:160].decode("utf8","replace")}
    d["s"]=time.time()-t; return d
note=lambda k,n: "Journal %s. " % k + " ".join("Note %d: on day %d the keeper at Cape %s wrote that %d ships passed and the oil would last %d days." % (i,i,k,3+i%7,40-i%30) for i in range(1,n+1)) + "\nIn one sentence, what do the notes say?"
out={}
def one(name, q, n=60):
    d=chat(q,n); out[name]=d.get("message",{}).get("content", d.get("error"))
    print("%-34s %s" % (name, d.get("error") or "read %6d tokens in %5.1f s; wrote at %5.1f/s: %s" % (d["prompt_eval_count"], d["prompt_eval_duration"]/1e9, d["eval_count"]/max(d["eval_duration"],1)*1e9, out[name][:50].replace("\n"," "))), flush=True)
one("story", "Write a long story about a lighthouse keeper and the sea.", 120)
one("20,000 tokens", note("Wrath", 780))
two=[None,None]
def go(i): two[i]=chat(note("Pair%d"%i, 600))
th=[threading.Thread(target=go,args=(i,)) for i in (0,1)]; [t.start() for t in th]; [t.join() for t in th]
out["pair0"],out["pair1"]=[d.get("message",{}).get("content", d.get("error")) for d in two]
print("two of 15,000 tokens at once:      ", [("%d tokens" % d["prompt_eval_count"]) if "error" not in d else d["error"] for d in two])
one("45,000 tokens", note("Horn", 1750))
one("45,000 again, a turn later", note("Horn", 1750)+" And who wrote them?")
one("story after the long ones", "Write a long story about a lighthouse keeper and the sea.", 120)
if len(sys.argv) > 2:
    time.sleep(float(sys.argv[2]))
    one("story after a rest", "Write a long story about a lighthouse keeper and the sea.", 120)
    one("a new question after the rest", "What is 17 * 23 + 9? Just the number.", 20)
json.dump(out, open(sys.argv[1],"w"), ensure_ascii=False)

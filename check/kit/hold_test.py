#!/usr/bin/env python3
# hold_test.py URL: replies held to a format, sampling options of the caller's, a long question, and words beside them
import json, urllib.request, sys, time, threading
U=sys.argv[1]; M="ornith-1.5:35b"
def chat(q, n=200, **kw):
    b={"model":M,"stream":False,"think":False,"messages":[{"role":"user","content":q}],"options":{"temperature":0.7,"num_predict":n,"seed":7}}
    for k,v in kw.items():
        if k=="options": b["options"].update(v)
        else: b[k]=v
    t=time.time()
    try: d=json.loads(urllib.request.urlopen(urllib.request.Request(U+"/api/chat", json.dumps(b).encode(), {"Content-Type":"application/json"}), timeout=600).read())
    except urllib.error.HTTPError as e: return {"error": e.read()[:200].decode("utf8","replace"), "s": time.time()-t}
    d["s"]=time.time()-t; return d
rate=lambda d: d.get("eval_count",0)/max(d.get("eval_duration",1),1)*1e9
qs=["List three fruits with their colours.","Give the capital and population of France.","Describe a cat: name, age, favourite food.","Is 17 a prime number? Answer with a field named prime.","把客厅的灯打开：给出动作和房间。"]
ok=0; rs=[]
for q in qs:
    d=chat(q, format="json"); c=d.get("message",{}).get("content","")
    try: json.loads(c); ok+=1
    except Exception: print("   not JSON:", repr(c[:100]), d.get("error"))
    rs.append(rate(d))
print("format json: valid in %d of %d, %.0f tok/s; e.g. %s" % (ok,len(qs),sum(rs)/len(rs), c[:70].replace("\n"," ")))
sch={"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"},"pets":{"type":"array","items":{"type":"string"}}},"required":["name","age","pets"]}
d=chat("Invent a person.", format=sch); c=d["message"]["content"]; v=json.loads(c)
print("a schema: %s | keys %s, age an integer %s, %.0f tok/s" % (c[:80].replace("\n"," "), sorted(v), isinstance(v.get("age"),int), rate(d)))
d=chat("Invent a person.", 1500, format=sch, think=True); m=d["message"]
try: json.loads(m["content"]); v="valid JSON"
except Exception: v="NOT JSON"
print("a schema, thinking first: thinking %d chars, wrote %d tokens (%s), then %s: %s" % (len(m.get("thinking") or ""), d.get("eval_count",0), d.get("done_reason"), v, repr(m["content"][:80])))
d=chat("Write four lines about the sea.", 80, options={"top_k":5,"repeat_penalty":1.3}); print("top_k 5 and a repeat penalty: %d tokens at %.0f/s: %s" % (d.get("eval_count",0), rate(d), d["message"]["content"][:60].replace("\n"," ")))
d1=chat("Write four lines about the sea.", 80, options={"temperature":0}); d2=chat("Write four lines about the sea.", 80, options={"temperature":0,"repeat_penalty":1.0001,"repeat_last_n":64})
print("no dice, written by the engine itself and chosen here: the same words %s (%.0f and %.0f tok/s)" % (d1["message"]["content"]==d2["message"]["content"], rate(d1), rate(d2)))
big="Note. The keeper wrote that the wind had turned and the oil would last. " * 2600
d=chat(big+"\nIn one sentence, what do the notes say?", 40, options={"temperature":0}); print("a 41,617-token question:", d.get("error") or "read %d tokens in %.1f s, %s" % (d["prompt_eval_count"], d["prompt_eval_duration"]/1e9, d["message"]["content"][:70]))
res={}
def go(k,f): res[k]=f()
th=[threading.Thread(target=go,args=("json",lambda: chat("Describe three planets: name, moons.", 250, format="json"))), threading.Thread(target=go,args=("story",lambda: chat("Write a long story about a lighthouse keeper and the sea.", 250, options={"temperature":0})))]
[t.start() for t in th]; [t.join() for t in th]
alone=chat("Write a long story about a lighthouse keeper and the sea.", 250, options={"temperature":0})
try: json.loads(res["json"]["message"]["content"]); j="valid"
except Exception: j="NOT valid (cut at 250 tokens?) "+repr(res["json"]["message"]["content"][-40:])
print("held and plain at once: JSON %s at %.0f tok/s; the story at %.0f, the same words as alone %s" % (j, rate(res["json"]), rate(res["story"]), res["story"]["message"]["content"]==alone["message"]["content"]))

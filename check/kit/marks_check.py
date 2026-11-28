import json, urllib.request, time
URL="http://127.0.0.1:11598/api/chat"
def ask(messages, n=60):
    body={"model":"ornith-1.5:35b","stream":False,"think":False,"messages":messages,"options":{"temperature":0,"num_predict":n}}
    t=time.time()
    d=json.loads(urllib.request.urlopen(urllib.request.Request(URL,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=600).read())
    return d["message"]["content"], d["prompt_eval_count"], d["prompt_eval_duration"]/1e9, time.time()-t
SYS="You are the house's helper. " + " ".join("Rule %d: when asked about room %d, answer briefly and name the room." % (i,i) for i in range(1,60))
def show(name, r, ref=None):
    print("%-44s question %4d tokens, read in %.3f s, %.2f s in all%s" % (name, r[1], r[2], r[3], "" if ref is None else ("; reply as the first time" if r[0]==ref[0] else "; REPLY DIFFERS")))
a=ask([{"role":"system","content":SYS},{"role":"user","content":"What is in room 7?"}]); show("system + question A, first time", a)
a2=ask([{"role":"system","content":SYS},{"role":"user","content":"What is in room 7?"}]); show("the same again", a2, a)
b=ask([{"role":"system","content":SYS},{"role":"user","content":"Is room 12 upstairs?"}]); show("same system, question B", b)
a3=ask([{"role":"system","content":SYS},{"role":"user","content":"What is in room 7?"}]); show("question A once more", a3, a)
c=ask([{"role":"system","content":SYS},{"role":"user","content":"What is in room 7?"},{"role":"assistant","content":a[0]},{"role":"user","content":"And room 8?"}]); show("A, its reply, a follow-up", c)
c2=ask([{"role":"system","content":SYS},{"role":"user","content":"What is in room 7?"},{"role":"assistant","content":a[0]},{"role":"user","content":"And room 8?"}]); show("that again", c2, c)
long="Here are notes.\n" + "\n".join("Note %d: the wind turned %s and %d ships passed." % (i, ["north","south","east","west"][i%4], i%9) for i in range(1,90)) + "\nIn one sentence, what are these?"
d=ask([{"role":"user","content":long}]); show("a long question without a system turn", d)
d2=ask([{"role":"user","content":long}]); show("the same again", d2, d)

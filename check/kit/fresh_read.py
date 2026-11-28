import json, urllib.request, time, sys, random
def ask(url, message, n=40):
    body={"model":"ornith-1.5:35b","stream":True,"think":False,"messages":[{"role":"user","content":message}],"options":{"temperature":0,"num_predict":n}}
    t=time.time(); first=None; last=None
    for l in urllib.request.urlopen(urllib.request.Request(url+"/api/chat",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=600):
        if not l.strip(): continue
        d=json.loads(l)
        if d.get("message",{}).get("content") and first is None: first=time.time()-t
        last=d
    return last["prompt_eval_count"], last["prompt_eval_count"]/last["prompt_eval_duration"]*1e9, first
def q(k, notes):
    text="\n".join("Note %d. On day %d the keeper of the light at Cape %s wrote that the wind had turned to the %s, that %d ships had passed before noon, and that the oil would last another %d days if the fog held off." % (i, i, k, ["north","south-west","east","north-west"][i%4], 3+i%7, 40-i%30) for i in range(1, notes+1))
    return "Journal %s. Here are a lighthouse keeper's notes.\n\n" % k + text + "\n\nIn three sentences, what do these notes tell us?"
names=["Meridian","Farewell","Wrath","Horn","Agulhas","Race","Finisterre","Sounion"]
random.seed(int(time.time()))
for name, url in (("ours","http://127.0.0.1:11598"),("kinfer","http://127.0.0.1:11590"),("ollama","http://127.0.0.1:11434"),("scratch","http://127.0.0.1:11597")):
    if len(sys.argv)>1 and sys.argv[1] not in name: continue
    for notes in (28, 8):
        r=[ask(url, q(random.choice(names)+str(random.randint(0,99999)), notes)) for _ in range(3)]
        print("%-8s a new question of %4d tokens: read at %s tok/s; first word after %s s" % (name, r[0][0], ", ".join("%.0f"%x[1] for x in r), ", ".join("%.2f"%x[2] for x in r)))

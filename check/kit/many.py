import json, urllib.request, time, sys, threading
QS = ["Write a long story about a lighthouse keeper and the sea.", "请写一篇长文，详细介绍中国的二十四节气，每个节气写一段。", "Write a complete Python module that parses CSV files with quoted fields, with a class, error handling, type hints and docstrings."]
def ask(url, message, n):
    body={"model":"ornith-1.5:35b","stream":False,"think":False,"messages":[{"role":"user","content":message}],"options":{"temperature":0,"num_predict":n,"seed":1}}
    d=json.loads(urllib.request.urlopen(urllib.request.Request(url+"/api/chat",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=900).read())
    return d.get("eval_count",0), d.get("eval_count",0)/max(d.get("eval_duration",1),1)*1e9
name, url = sys.argv[1], sys.argv[2]
ask(url, "Hi.", 4)
for k in [int(x) for x in sys.argv[3].split(",")]:
    out=[None]*k
    def go(i): out[i]=ask(url, QS[i%3]+" (%d)"%i, 300)
    t0=time.time(); th=[threading.Thread(target=go,args=(i,)) for i in range(k)]
    [t.start() for t in th]; [t.join() for t in th]
    wall=time.time()-t0
    print("%-8s %2d at once: %6.1f tokens a second together (each %s)" % (name, k, sum(o[0] for o in out)/wall, ", ".join("%.0f"%o[1] for o in out)), flush=True)

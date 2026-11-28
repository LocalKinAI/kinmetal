import json, urllib.request, time, sys, random
def ask(url, message, n=2):
    body={"model":"ornith-1.5:35b","stream":False,"think":False,"messages":[{"role":"user","content":message}],"options":{"temperature":0,"num_predict":n}}
    d=json.loads(urllib.request.urlopen(urllib.request.Request(url+"/api/chat",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=600).read())
    return d["prompt_eval_count"], d["prompt_eval_count"]/d["prompt_eval_duration"]*1e9
def q(k, notes):
    text="\n".join("Note %d. On day %d the keeper of the light at Cape %s wrote that the wind had turned to the %s, that %d ships had passed before noon, and that the oil would last another %d days if the fog held off." % (i, i, k, ["north","south-west","east","north-west"][i%4], 3+i%7, 40-i%30) for i in range(1, notes+1))
    return "Journal %s. Here are a lighthouse keeper's notes.\n\n" % k + text + "\n\nIn three sentences, what do these notes tell us?"
random.seed(int(time.time()))
urls={"ours":"http://127.0.0.1:11598","kinfer":"http://127.0.0.1:11590","ollama":"http://127.0.0.1:11434"}
for name in sys.argv[1:]:
    url=urls[name]
    ask(url, q("warm%d"%random.randint(0,99999), 28)); 
    for notes in (28, 8):
        out=[]
        for gap in (0, 4, 15):
            time.sleep(gap)
            r=[ask(url, q("g%d"%random.randint(0,9999999), notes)) for _ in range(2)]
            out.append("%gs: %.0f then %.0f" % (gap, r[0][1], r[1][1]))
        print("%-7s %4d tokens, after a rest of " % (name, r[0][0]) + "; ".join(out), flush=True)

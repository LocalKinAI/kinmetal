import json, urllib.request, time, sys, random
def ask(url, message, n=200):
    body={"model":"ornith-1.5:35b","stream":False,"think":False,"messages":[{"role":"user","content":message}],"options":{"temperature":0,"num_predict":n}}
    t=time.time()
    d=json.loads(urllib.request.urlopen(urllib.request.Request(url+"/api/chat",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=900).read())
    return d["prompt_eval_count"], d["prompt_eval_count"]/d["prompt_eval_duration"]*1e9, d["eval_count"], d["eval_count"]/d["eval_duration"]*1e9, time.time()-t, d["message"]["content"]
def q(k, notes):
    text="\n".join("Note %d. On day %d the keeper of the light at Cape %s wrote that the wind had turned to the %s, that %d ships had passed before noon, and that the oil would last another %d days if the fog held off." % (i, i, k, ["north","south-west","east","north-west"][i%4], 3+i%7, 40-i%30) for i in range(1, notes+1))
    return "Journal %s. Here are a lighthouse keeper's notes.\n\n" % k + text + "\n\nIn three sentences, what do these notes tell us? Then write a short story of 200 words about this keeper."
urls={"ours":"http://127.0.0.1:11598","kinfer":"http://127.0.0.1:11590","ollama":"http://127.0.0.1:11434"}
random.seed(int(time.time()))
for name in sys.argv[2:]:
    ask(urls[name], "Hi.", 4)
    for notes in [int(x) for x in sys.argv[1].split(",")]:
        r=[ask(urls[name], q("K%d" % random.randint(0,999999), notes)) for _ in range(2)]
        print("%-7s question of %5d tokens: read at %s tok/s, written at %s tok/s, %s s in all" % (name, r[0][0], " / ".join("%.0f"%x[1] for x in r), " / ".join("%.0f"%x[3] for x in r), " / ".join("%.1f"%x[4] for x in r)), flush=True)

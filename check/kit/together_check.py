import json, threading, urllib.request, time
URL="http://127.0.0.1:11598/api/chat"
Q=["Write a short story about a lighthouse keeper who finds a message in a bottle.",
   "用中文介绍一下长城的历史，大约两百字。",
   "Write a Python function that merges two sorted lists, with comments.",
   "Explain why the sky is blue in simple terms.",
   "List five facts about the planet Mars.",
   "请用中文写一首关于秋天的短诗，并解释它的意思。"]
def ask(m, n=200, stream=False):
    body={"model":"ornith-1.5:35b","stream":stream,"think":False,"messages":[{"role":"user","content":m}],"options":{"temperature":0,"num_predict":n}}
    r=urllib.request.urlopen(urllib.request.Request(URL,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=600)
    if not stream: return json.loads(r.read())["message"]["content"]
    return "".join(json.loads(l).get("message",{}).get("content","") for l in r if l.strip())
alone=[ask(q) for q in Q]
def together(k, stream):
    out=[None]*k
    def go(i): out[i]=ask(Q[i], stream=stream)
    th=[threading.Thread(target=go,args=(i,)) for i in range(k)]
    t=time.time(); [x.start() for x in th]; [x.join() for x in th]
    return out, time.time()-t
for k, stream in ((2,False),(4,False),(4,True),(6,True)):
    out, s = together(k, stream)
    same=[out[i]==alone[i] for i in range(k)]
    print("%d at once%s: %s  (%.1f s)" % (k, ", streamed" if stream else "", "every reply as when asked alone" if all(same) else "DIFFERENT: %s" % same, s))
    for i in range(k):
        if not same[i]:
            n=0
            while n<min(len(out[i]),len(alone[i])) and out[i][n]==alone[i][n]: n+=1
            print("   reply %d differs after %d of %d characters: %r | %r" % (i, n, len(alone[i]), out[i][max(0,n-20):n+25], alone[i][max(0,n-20):n+25]))
# staggered: a second request arrives while the first is being written
out=[None]*2
def late(i, wait):
    time.sleep(wait); out[i]=ask(Q[i])
th=[threading.Thread(target=late,args=(0,0)),threading.Thread(target=late,args=(1,0.5))]
[x.start() for x in th]; [x.join() for x in th]
print("one joining half a second after the other:", "as alone" if out[0]==alone[0] and out[1]==alone[1] else "DIFFERENT %s" % [out[0]==alone[0], out[1]==alone[1]])

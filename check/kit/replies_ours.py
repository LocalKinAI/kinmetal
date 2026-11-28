import json, urllib.request, hashlib, sys, time
URL="http://127.0.0.1:11598/api/chat"
Q=[("story","Write a long story about a lighthouse keeper and the sea."),
   ("chinese","请写一篇长文，详细介绍中国的二十四节气，每个节气写一段。"),
   ("python","Write a complete Python module that parses CSV files with quoted fields, with a class, error handling, type hints and docstrings."),
   ("mixed","First explain in three paragraphs of plain prose why caching speeds programs up. Then write a complete Python class implementing an LRU cache with type hints and docstrings, and after it a Go version of the same."),
   ("json","List the eight planets as a JSON array of objects with name, diameter_km and moons. Only the JSON."),
   ("math","Solve step by step: a train leaves at 9:15 going 84 km/h, another leaves the same station at 10:00 going 112 km/h on the same track. When does the second catch the first? Show the arithmetic.")]
out={}; texts={}
for name,q in Q:
    body={"model":"ornith-1.5:35b","stream":False,"think":False,"messages":[{"role":"user","content":q}],"options":{"temperature":0,"num_predict":500,"seed":1}}
    d=json.loads(urllib.request.urlopen(urllib.request.Request(URL,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=900).read())
    t=d["message"]["content"]
    texts[name]=t
    out[name]=(hashlib.md5(t.encode()).hexdigest()[:10], d["eval_count"], d["eval_count"]/d["eval_duration"]*1e9)
print(" ".join("%s %s %d tok %.1f/s |" % ((k,)+v) for k,v in out.items()))
json.dump(texts, open(sys.argv[1],"w"))

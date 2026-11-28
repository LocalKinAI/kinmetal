import json, urllib.request, time, sys, hashlib
U=sys.argv[1]; M="ornith-1.5:35b"
def post(path, body):
    t=time.time()
    d=json.loads(urllib.request.urlopen(urllib.request.Request(U+path,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=900).read())
    return d, time.time()-t
def chat(name, msgs, n, think=None, tools=None, temp=0):
    b={"model":M,"stream":False,"messages":msgs,"options":{"temperature":temp,"num_predict":n,"seed":1}}
    if think is not None: b["think"]=think
    if tools: b["tools"]=tools
    d,s=post("/api/chat",b); m=d["message"]
    th=m.get("thinking") or ""; c=m.get("content") or ""; tc=m.get("tool_calls")
    print("%-26s read %5d tok at %5.0f/s; wrote %4d at %5.1f/s; thinking %4d chars %s; content %4d chars %s%s" % (name, d.get("prompt_eval_count",0), d.get("prompt_eval_count",0)/max(d.get("prompt_eval_duration",1),1)*1e9, d.get("eval_count",0), d.get("eval_count",0)/max(d.get("eval_duration",1),1)*1e9, len(th), hashlib.md5(th.encode()).hexdigest()[:6], len(c), hashlib.md5(c.encode()).hexdigest()[:6], ("; calls "+json.dumps(tc, ensure_ascii=False)[:90]) if tc else ""), flush=True)
    return d
def notes(k, n):
    return "Journal %s. Here are a lighthouse keeper's notes.\n\n" % k + "\n".join("Note %d. On day %d the keeper of the light at Cape %s wrote that the wind had turned to the %s, that %d ships had passed before noon, and that the oil would last another %d days if the fog held off." % (i, i, k, ["north","south-west","east","north-west"][i%4], 3+i%7, 40-i%30) for i in range(1, n+1)) + "\n\nIn three sentences, what do these notes tell us?"
W=[{"type":"function","function":{"name":"get_weather","description":"Get the weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city"]}}}]
chat("hello", [{"role":"user","content":"Hi."}], 8, False)
chat("story, think off", [{"role":"user","content":"Write a long story about a lighthouse keeper and the sea."}], 300, False)
chat("json, think off", [{"role":"user","content":"Output a JSON array of 12 objects describing European countries, each with the keys name, capital, population, area_km2, currency and languages (an array). Output only the JSON."}], 300, False)
chat("sum, think on", [{"role":"user","content":"What is 17 * 23 + 9? Think it through."}], 600, True)
chat("sum, think not said", [{"role":"user","content":"What is 17 * 23 + 9?"}], 600, None)
chat("weather, tools", [{"role":"user","content":"What's the weather in Paris, in celsius?"}], 200, False, W)
chat("weather, tools, thinking", [{"role":"user","content":"What's the weather in Paris, in celsius?"}], 400, True, W)
chat("system + question", [{"role":"system","content":"You are a terse assistant. Answer in one sentence."},{"role":"user","content":"Why is the sky blue?"}], 100, False)
chat("two turns", [{"role":"user","content":"My name is Ada."},{"role":"assistant","content":"Nice to meet you, Ada."},{"role":"user","content":"What is my name?"}], 60, False)
chat("long question", [{"role":"user","content":notes("Wrath"+sys.argv[2], 28)}], 120, False)
chat("longer question", [{"role":"user","content":notes("Horn"+sys.argv[2], 96)}], 120, False)
d,s=post("/v1/chat/completions",{"model":M,"messages":[{"role":"user","content":"Say hello in five words."}],"temperature":0,"max_tokens":40,"chat_template_kwargs":{"enable_thinking":False}})
print("openai:", json.dumps(d["choices"][0]["message"], ensure_ascii=False)[:160], d.get("usage"))

#!/usr/bin/env python3
"""tools.py: the same requests with functions to our engine (port 11598) and to kinfer (11590), side by side."""
import json, sys, urllib.request
ENGINES = {"ours": "http://127.0.0.1:11598", "kinfer": "http://127.0.0.1:11590"}
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city right now.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "set_light", "description": "Switch a room's light on or off.",
        "parameters": {"type": "object", "properties": {"room": {"type": "string"}, "on": {"type": "boolean"}}, "required": ["room", "on"]}}},
    {"type": "function", "function": {"name": "add", "description": "Add two numbers.",
        "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}}},
]
def post(url, path, body, stream=False):
    req = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = r.read().decode()
    if not stream: return json.loads(raw)
    return raw
def ollama(url, messages, tools=TOOLS, stream=False):
    return post(url, "/api/chat", {"model": "ornith-1.5:35b", "stream": stream, "think": False, "messages": messages, "tools": tools, "options": {"temperature": 0, "num_predict": 200}}, stream)
def show(d):
    m = d["message"]
    calls = [(c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []]
    return "calls %s  said %r  (question %d tokens, %d written)" % (json.dumps(calls, ensure_ascii=False), m.get("content", "")[:70], d.get("prompt_eval_count", -1), d.get("eval_count", -1))
ok = True
for name, q in [("weather", "What's the weather in Paris, in celsius?"), ("a boolean", "Turn off the light in the kitchen."), ("numbers", "What is 17.5 plus 4? Use the function."), ("no function", "Say hello in five words."), ("中文", "把客厅的灯打开。")]:
    print("== %s: %s" % (name, q))
    got = {}
    for e, url in ENGINES.items():
        d = ollama(url, [{"role": "user", "content": q}])
        got[e] = [(c["function"]["name"], c["function"]["arguments"]) for c in d["message"].get("tool_calls") or []]
        print("   %-7s %s" % (e, show(d)))
    same = got["ours"] == got["kinfer"]
    ok &= same
    print("   the same asking:", same)
print("== the round trip: a function's result goes back, the model answers")
for e, url in ENGINES.items():
    msgs = [{"role": "system", "content": "You are a helpful assistant in a house."}, {"role": "user", "content": "What's the weather in Paris, in celsius?"}]
    d = ollama(url, msgs)
    call = d["message"]["tool_calls"][0]
    msgs += [d["message"], {"role": "tool", "content": json.dumps({"temperature": 18, "sky": "cloudy"})}]
    d2 = ollama(url, msgs)
    print("   %-7s asked %s; then said %r (question %d tokens)" % (e, json.dumps(call["function"]), d2["message"]["content"][:110], d2.get("prompt_eval_count", -1)))
print("== OpenAI's dialect")
for e, url in ENGINES.items():
    body = {"model": "ornith-1.5:35b", "messages": [{"role": "user", "content": "Turn off the light in the kitchen."}], "tools": TOOLS, "temperature": 0, "max_tokens": 200, "think": False, "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}
    d = post(url, "/v1/chat/completions", body)
    c = d["choices"][0]
    print("   %-7s whole:    finish %s, calls %s" % (e, c["finish_reason"], json.dumps([(t["function"]["name"], t["function"]["arguments"]) for t in c["message"].get("tool_calls") or []])))
    raw = post(url, "/v1/chat/completions", dict(body, stream=True), stream=True)
    name, args, fin = "", "", None
    for l in raw.splitlines():
        if not l.startswith("data: {"): continue
        ch = json.loads(l[6:])["choices"][0]
        for t in ch["delta"].get("tool_calls") or []:
            name += t["function"].get("name") or ""; args += t["function"].get("arguments") or ""
        fin = ch.get("finish_reason") or fin
    print("   %-7s streamed: finish %s, call %s %s" % (e, fin, name, args))
print("== Ollama's dialect, streamed")
for e, url in ENGINES.items():
    raw = ollama(url, [{"role": "user", "content": "Turn off the light in the kitchen."}], stream=True)
    lines = [json.loads(l) for l in raw.splitlines() if l.strip()]
    calls = [(c["function"]["name"], c["function"]["arguments"]) for l in lines for c in l["message"].get("tool_calls") or []]
    print("   %-7s %d lines, calls %s, done %s" % (e, len(lines), json.dumps(calls), lines[-1]["done"]))
print("every asking the same as kinfer's:", ok)

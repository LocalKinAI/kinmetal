"""cache_test.py PORT MODEL...: what the usage says was cached, for a conversation going on and for a second one with the same system prompt."""
import http.client, json, sys
PORT = int(sys.argv[1])
def req(path, body):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=600)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); return r.status, json.loads(r.read())
sysm = "You are a careful assistant. " + "Remember the house rules: be brief, be kind, be exact. " * 60
for m in sys.argv[2:]:
    msgs = [{"role": "system", "content": sysm}, {"role": "user", "content": "Question 1: say ok."}]
    for turn in (1, 2, 3):
        s, d = req("/v1/chat/completions", {"model": m, "messages": msgs, "max_tokens": 8, "temperature": 0, "think": False})
        u = d["usage"]; print(f"{m[:26]} one conversation, turn {turn}: prompt {u['prompt_tokens']}, cached {u['prompt_tokens_details']['cached_tokens']}")
        msgs += [{"role": "assistant", "content": d["choices"][0]["message"]["content"] or "ok"}, {"role": "user", "content": f"Question {turn+1}: say ok again."}]
    s, d = req("/v1/chat/completions", {"model": m, "messages": [{"role": "system", "content": sysm}, {"role": "user", "content": "Another conversation: say hi."}], "max_tokens": 8, "temperature": 0, "think": False})
    u = d["usage"]; print(f"{m[:26]} a second conversation, same system prompt: prompt {u['prompt_tokens']}, cached {u['prompt_tokens_details']['cached_tokens']}")
    s, d = req("/v1/messages", {"model": m, "max_tokens": 8, "system": sysm, "thinking": {"type": "disabled"}, "messages": [{"role": "user", "content": "Another conversation: say hi."}, {"role": "assistant", "content": "hi"}, {"role": "user", "content": "And again."}]})
    print(f"{m[:26]} Anthropic usage: {d['usage']}")

#!/usr/bin/env python3
"""top.py <model.gguf> <user message> [steps]: the five likeliest next tokens, step by step, from llama.cpp
(on the graphics processor, nothing rounded) and from kcore (its unrounded path, then its usual one)."""
import subprocess, sys, os, json, time, math, urllib.request
M, MSG = sys.argv[1], sys.argv[2]
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
HERE = os.path.dirname(os.path.abspath(__file__))
KCORE = os.path.join(HERE, "..", "target", "release", "kcore")
PROMPT = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n" % MSG
PORT = 18099
srv = subprocess.Popen(["/opt/homebrew/bin/llama-server", "-m", M, "--port", str(PORT), "-ngl", "99", "-c", "2048", "--log-disable"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    for _ in range(120):
        try:
            if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2)).get("status") == "ok": break
        except Exception: time.sleep(0.5)
    req = urllib.request.Request("http://127.0.0.1:%d/completion" % PORT, json.dumps({"prompt": PROMPT, "n_predict": STEPS, "temperature": 0, "n_probs": 5, "cache_prompt": False}).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=120))
    print("llama.cpp (graphics processor):")
    for step in d.get("completion_probabilities", []):
        tops = step.get("top_logprobs") or step.get("top_probs") or step.get("probs") or []
        row = []
        for t in tops:
            p = t["prob"] if "prob" in t else math.exp(t["logprob"])
            row.append("%r %.4f" % (t.get("token", t.get("tok_str")), p))
        print("   " + " | ".join(row))
finally:
    srv.terminate(); srv.wait()
for label, env in (("kcore, nothing rounded:", {"KCORE_EXACT": "1"}), ("kcore, as it runs:", {})):
    e = dict(os.environ, KCORE_TOP="1", **env)
    r = subprocess.run([KCORE, M, "chat", MSG, str(STEPS)], capture_output=True, text=True, env=e)
    print(label)
    for l in r.stderr.splitlines():
        if "top:" in l: print("   " + l.split("top:", 1)[1].strip())
    print("   text:", repr(r.stdout.strip()))

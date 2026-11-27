#!/usr/bin/env python3
"""compare.py: ornith on our own graphics-processor engine beside the others on this machine, the same
questions to each, the likeliest token each time (temperature 0), thinking off.
   compare.py write | long | prompt | first | four | text     (one kind of comparison at a time)"""
import json, os, re, subprocess, sys, time, threading, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
KGPU = os.path.join(HERE, "..", "target", "release", "kgpu")
MODEL = os.path.expanduser("~/.kinfer/models/ornith-1.5-35b.gguf")
SERVERS = {"ours, kept loaded": "http://127.0.0.1:11598", "kinfer (with its draft)": "http://127.0.0.1:11590", "kinfer, drafts off": "http://127.0.0.1:11597", "ollama": "http://127.0.0.1:11434"}
QUESTIONS = {
    "a story in English": "Write a long story about a lighthouse keeper and the sea.",
    "Chinese prose": "请写一篇长文，详细介绍中国的二十四节气，每个节气写一段。",
    "Python code": "Write a complete Python module that parses CSV files with quoted fields, with a class, error handling, type hints and docstrings.",
}

def up(url):
    try:
        urllib.request.urlopen(url + "/api/version", timeout=3).read(); return True
    except Exception:
        return False

def ask(url, message, n, stream=False):
    """-> dict(text, made, tps, prompt, prompt_tps, first_s, total_s)"""
    body = {"model": "ornith-1.5:35b", "stream": stream, "think": False, "messages": [{"role": "user", "content": message}],
            "options": {"temperature": float(os.environ.get("TEMP", "0")), "num_predict": n, "seed": 1}}
    req = urllib.request.Request(url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); first = None; text = ""; last = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            if not line.strip(): continue
            d = json.loads(line)
            if "error" in d: raise RuntimeError(d["error"])
            piece = d.get("message", {}).get("content", "")
            if piece and first is None: first = time.time() - t0
            text += piece; last = d
    return dict(text=text, made=last.get("eval_count", 0), tps=last.get("eval_count", 0) / max(last.get("eval_duration", 1), 1) * 1e9,
                prompt=last.get("prompt_eval_count", 0), prompt_tps=last.get("prompt_eval_count", 0) / max(last.get("prompt_eval_duration", 1), 1) * 1e9,
                first_s=first, total_s=time.time() - t0)

def ours(message, n, ahead):
    t0 = time.time()
    r = subprocess.run([KGPU, MODEL, "ornith", message, str(n)], capture_output=True, text=True, env=dict(os.environ, KGPU_AHEAD=str(ahead)))
    m = re.search(r"prompt ([\d.]+) tok/s; (\d+) tokens made, ([\d.]+) tok/s", r.stderr)
    l = re.search(r"after ([\d.]+) s; prompt (\d+) tokens", r.stderr)
    if not m: raise RuntimeError(r.stderr[-400:])
    prompt, ptps = int(l.group(2)), float(m.group(1))
    return dict(text=r.stdout.rstrip("\n"), made=int(m.group(2)), tps=float(m.group(3)), prompt=prompt, prompt_tps=ptps,
                first_s=prompt / ptps + 1 / float(m.group(3)), load_s=float(l.group(1)), total_s=time.time() - t0)

# ONLY=ours,ollama (parts of names): the engines to run. The graphics processor has room for two copies of the
# model, not for all of them at once: the others are run one at a time.
ONLY = [x for x in os.environ.get("ONLY", "").split(",") if x]
def wanted(name):
    return not ONLY or any(x in name for x in ONLY)
SERVERS = {k: v for k, v in SERVERS.items() if wanted(k)}

def engines():
    e = [("ours, looks every token", lambda q, n: ours(q, n, 1)), ("ours, looks every 8", lambda q, n: ours(q, n, 8))] if wanted("ours") else []
    for name, url in SERVERS.items():
        if up(url): e.append((name, lambda q, n, url=url: ask(url, q, n)))
    return e

def same(a, b):
    k = 0
    while k < min(len(a), len(b)) and a[k] == b[k]: k += 1
    return k

what = sys.argv[1] if len(sys.argv) > 1 else "write"
if what == "write":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    E = engines(); res = {name: {} for name, _ in E}
    for rnd in range(2):
        for q, message in QUESTIONS.items():
            for name, f in E:
                r = f(message, n)
                res[name].setdefault(q, []).append(r)
    print("written tokens a second, %d tokens, best of 2 (tokens of the question in brackets)" % n)
    print("%-28s" % "" + "".join("%-26s" % q for q in QUESTIONS))
    for name, _ in E:
        print("%-28s" % name + "".join("%-26s" % ("%6.1f  (%d)" % (max(x["tps"] for x in res[name][q]), res[name][q][0]["prompt"])) for q in QUESTIONS))
elif what == "long":
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    for name, f in engines():
        if "every token" in name: continue
        r = f(QUESTIONS["Chinese prose"], n)
        print("%-28s %5d tokens at %6.1f tok/s, %5.1f s in all" % (name, r["made"], r["tps"], r["total_s"]))
elif what == "prompt":
    text = "\n".join("Note %d. On day %d the keeper of the light at Cape Meridian wrote that the wind had turned to the %s, that %d ships had passed before noon, and that the oil would last another %d days if the fog held off." % (i, i, ["north", "south-west", "east", "north-west"][i % 4], 3 + i % 7, 40 - i % 30) for i in range(1, 29))
    message = "Here are a lighthouse keeper's notes.\n\n" + text + "\n\nIn three sentences, what do these notes tell us?"
    for name, f in engines():
        if "every 8" in name: continue
        r = f(message, 80); r2 = f(message, 80)
        print("%-28s question of %4d tokens read at %7.1f tok/s the first time, %8.1f the second; first word after %5.2f s, %5.2f s" % (name, r["prompt"], r["prompt_tps"], r2["prompt_tps"], r["first_s"], r2["first_s"]))
elif what == "first":
    for name, url in SERVERS.items():
        if not up(url): continue
        ask(url, "Hi.", 4)
        r = [ask(url, "Why is the sky blue? Answer in two sentences. (%d)" % i, 30, stream=True) for i in range(3)]
        print("%-28s first word after %.3f s (best of 3), question of %d tokens" % (name, min(x["first_s"] for x in r), r[0]["prompt"]))
    if not wanted("ours"): sys.exit()
    r = [ours("Why is the sky blue? Answer in two sentences. (%d)" % i, 30, 1) for i in range(3)]
    print("%-28s first word after %.3f s once the model is on the graphics processor (best of 3; putting it there takes %.1f s each run)" % ("ours", min(x["first_s"] for x in r), r[0]["load_s"]))
elif what == "four":
    for name, url in SERVERS.items():
        if not up(url) or "off" in name: continue
        for k in (1, 2, 4):
            out = [None] * k
            def go(i): out[i] = ask(url, list(QUESTIONS.values())[i % 3] + " (%d)" % i, 300)
            t0 = time.time(); th = [threading.Thread(target=go, args=(i,)) for i in range(k)]
            [t.start() for t in th]; [t.join() for t in th]
            wall = time.time() - t0
            print("%-28s %d at once: %6.1f tokens a second together (each %s)" % (name, k, sum(o["made"] for o in out) / wall, ", ".join("%.0f" % o["tps"] for o in out)))
